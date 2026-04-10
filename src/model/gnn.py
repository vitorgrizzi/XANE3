import torch
import torch.nn as nn
from e3nn import o3
from torch_scatter import scatter_add

from src.model import MultiScaleGaussianBasis, AtomicEmbedding, InteractionBlock, AbsorberQueryAttention


class XANES_E3GNN(nn.Module):
    def __init__(self, 
                 max_z=100, 
                 num_layers=4, 
                 lmax=2, 
                 mul_0=32, 
                 mul_1=16, 
                 mul_2=8,
                 r_max=5.0,
                 num_basis=200,
                 num_radial=16,
                 radial_basis_type='bessel',
                 basis_scales=[0.1, 0.5, 1.0, 2.0, 4.0],
                 emin=-30, emax=100,
                 dropout=0.1,
                 global_bg=True,
                 pred_E0=False):
        super().__init__()
        
        # Store multiplicities for use in forward()
        self.mul_0 = mul_0
        self.mul_1 = mul_1
        self.mul_2 = mul_2
        
        # 1. Embeddings & Irreps
        self.embedding = AtomicEmbedding(max_z, mul_0)
        
        # Define hidden irreps: e.g. f"{mul_0}x0e + {mul_1}x1o + {mul_2}x2e"
        hidden_list = [(mul_0, "0e")]
        if lmax >= 1: hidden_list.append((mul_1, "1o"))
        if lmax >= 2: hidden_list.append((mul_2, "2e"))
        self.irreps_hidden = o3.Irreps(hidden_list)
        
        # Input irreps to first layer: just scalars (0e) from embedding
        self.irreps_in = o3.Irreps(f"{mul_0}x0e")
        
        # 2. Backbone Interaction Blocks
        self.layers = nn.ModuleList()
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax)
        
        # Layer 0: scalars -> hidden
        self.layers.append(
            InteractionBlock(
                irreps_in=self.irreps_in,
                irreps_out=self.irreps_hidden,
                irreps_sh=self.irreps_sh,
                number_of_radial_basis_functions=num_radial,
                r_max=r_max,
                radial_basis_type=radial_basis_type,
            )
        )
        
        # Subsequent layers: hidden -> hidden
        for _ in range(num_layers - 1):
             self.layers.append(
                InteractionBlock(
                    irreps_in=self.irreps_hidden,
                    irreps_out=self.irreps_hidden,
                    irreps_sh=self.irreps_sh,
                    number_of_radial_basis_functions=num_radial,
                    r_max=r_max,
                    radial_basis_type=radial_basis_type,
                )
             )
             
        # 3. Pooling
        self.pooling = AbsorberQueryAttention(
            irep_in=self.irreps_hidden,
            hidden_dim=mul_0
        )
        
        # 4. Readout Head
        # s_a (mul_0) + context (mul_0) + norm_v (mul_1) + norm_t (mul_2)
        readout_dim = mul_0 + mul_0 + mul_1 + mul_2
        
        # If we have a global background, the basis has size num_basis + 1
        n_out = num_basis + 1 if global_bg else num_basis
        
        self.readout_mlp = nn.Sequential(
            nn.Linear(readout_dim, 256),
            nn.SiLU(),
            nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(256, n_out)
        )
        # Add dropout after SiLU because dropout scales surviving neurons by 1/(1-p), 
        # so adding it before could cause problems for z<0 values and since SiLU is not bounded
        # the scale of the output is preserved.
        
        self.pred_E0 = pred_E0
        if self.pred_E0:
            # Separate pooling for E0
            # self.pooling_e0 = AbsorberQueryAttention(
            #     irep_in=self.irreps_hidden,
            #     hidden_dim=mul_0
            # )
            self.e0_readout = nn.Sequential(
                nn.Linear(readout_dim, readout_dim // 2),
                nn.SiLU(),
                nn.Linear(readout_dim // 2, 1)
            )
            # Register buffers so the model nows how to reconstruct E0 from z-scores. 
            # Standard values are just identity placeholders (updated in train.py)
            self.register_buffer('e0_mean', torch.tensor(0.0))
            self.register_buffer('e0_std', torch.tensor(1.0))

        # Basis
        self.basis = MultiScaleGaussianBasis(
            n_basis=num_basis, emin=emin, emax=emax, scales_ratios=basis_scales, global_bg=global_bg
        )
        
    def forward(self, data):
        """
        Args:
            data: PyG Data object with pos, z, edge_index, edge_shift,
                  batch, absorber_mask.  ``edge_shift`` carries the
                  Cartesian PBC displacement so that the true edge
                  vector is ``pos[dst] - pos[src] + edge_shift``.
        """
        # Fallback for data.z vs data.x
        if hasattr(data, 'z') and data.z is not None:
             z = data.z
        else:
             raise ValueError("data.z is None")
             
        pos = data.pos # (N, 3)
        edge_index = data.edge_index # (2, N_edges)
        batch = data.batch # (N,)
        
        # Embed
        h = self.embedding(z) # (N, mul_0)
        
        # Edge attributes  (PBC-aware)
        edge_src, edge_dst = edge_index # edge_src and edge_dst are of shape (N_edges,)
        edge_shift = getattr(data, 'edge_shift', torch.zeros_like(pos[edge_src])) # (N_edges, 3)
        vec = pos[edge_dst] - pos[edge_src] + edge_shift # (N_edges, 3)
        edge_len = vec.norm(dim=1) # (N_edges,)
        edge_sh = o3.spherical_harmonics(
            self.irreps_sh, vec, normalize=True, normalization='component'
        ) # (N_edges, irreps_sh.dim)
        
        # Interaction Blocks
        for layer in self.layers:
            h = layer(
                x=h, edge_attr=edge_sh, edge_length=edge_len,
                edge_src=edge_src, edge_dst=edge_dst,
            ) # (N, irreps_hidden.dim)
            # Note that all edge_attr, edge_length, edge_src, edge_dst are computed once
            # and passed through all layers (they are constant). Only `x` changes.

        # Slice features by irrep type using stored multiplicities
        current_idx = 0
        slices = []
        for multiplicity, irrep in self.irreps_hidden:
            length = multiplicity * irrep.dim
            slices.append((current_idx, current_idx + length))
            current_idx += length
            
        s_range, v_range, t_range = slices[0], slices[1], slices[2]
        
        scalars_all = h[:, s_range[0]:s_range[1]]
        l1_all = h[:, v_range[0]:v_range[1]].reshape(-1, self.mul_1, 3)
        l2_all = h[:, t_range[0]:t_range[1]].reshape(-1, self.mul_2, 5)
        
        # Absorber-specific features aggregation (Linear combination of sites)
        mask = data.absorber_mask
        batch_abs = batch[mask]
        num_graphs = int(batch.max()) + 1
        
        s_site = scalars_all[mask] 
        v_site = l1_all[mask]      
        t_site = l2_all[mask]      
        
        # Invariant norms per site (more stable and rotation invariant)
        nv_site = torch.norm(v_site, dim=-1) # [N_absorbers, mul_1]
        nt_site = torch.norm(t_site, dim=-1) # [N_absorbers, mul_2]

        # Average features across absorbers per graph
        s_a = scatter_add(s_site, batch_abs, dim=0, dim_size=num_graphs)
        norm_v = scatter_add(nv_site, batch_abs, dim=0, dim_size=num_graphs)
        norm_t = scatter_add(nt_site, batch_abs, dim=0, dim_size=num_graphs)
        
        n_abs = scatter_add(torch.ones_like(batch_abs, dtype=torch.float), batch_abs, dim=0, dim_size=num_graphs).clamp(min=1).unsqueeze(1)
        s_a, norm_v, norm_t = s_a / n_abs, norm_v / n_abs, norm_t / n_abs
        
        # Context Pooling
        c = self.pooling(h, mask, batch) # [N_graph, mul_0]
        
        # Concatenate & predict coefficients
        z_readout = torch.cat([s_a, c, norm_v, norm_t], dim=1) 
        coeffs = self.readout_mlp(z_readout)
        
        e0 = None
        if self.pred_E0:
            # Separate pooling for E0 with detached backbone features (Approach 1 + 3)
            # c_e0 = self.pooling_e0(h.detach(), mask, batch)
            
            # Disconnects the E0 head from the rest of the network
            z_readout_e0 = torch.cat([s_a.detach(), c.detach(), norm_v.detach(), norm_t.detach()], dim=1)
            
            e0 = self.e0_readout(z_readout_e0)
            
        return coeffs, e0
    
    def predict_spectra(self, data, energy_grid):
        coeffs, e0 = self.forward(data) # coeffs: [n_graphs_in_batch, n_basis], e0: [n_graphs_in_batch, 1]
            
        energy_grid = energy_grid.to(coeffs.device) # device guard
        basis_matrix = self.basis(energy_grid) # [N_E, n_basis]
        
        spectra = torch.matmul(coeffs, basis_matrix.T) # [n_graphs_in_batch, N_E]
        
        return spectra, e0
