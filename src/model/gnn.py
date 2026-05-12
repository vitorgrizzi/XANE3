import torch
import torch.nn as nn
from e3nn import o3
from torch_scatter import scatter_add

from src.model import MultiScaleGaussianBasis, AtomicEmbedding, InteractionBlock, AbsorberQueryAttention


class ReadoutMoEAdapter(nn.Module):
    """Small absorber-Z-routed residual adapter for the spectrum readout."""
    def __init__(self, max_z, num_experts, input_dim, output_dim):
        super().__init__()
        if num_experts < 0:
            raise ValueError("readout_moe_num_experts must be non-negative")
        if num_experts == 0:
            raise ValueError("ReadoutMoEAdapter requires at least one expert")

        self.num_experts = int(num_experts)
        hidden_dim = max(16, min(64, input_dim)) # bound to [16, 64]

        self.router_logits = nn.Embedding(max_z + 1, self.num_experts)
        nn.init.zeros_(self.router_logits.weight)

        self.experts = nn.ModuleList()
        for _ in range(self.num_experts):
            expert = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, output_dim),
            )
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)
            self.experts.append(expert)

    def forward(self, env, z_abs):
        gate = torch.softmax(self.router_logits(z_abs), dim=-1)
        expert_outputs = torch.stack([expert(env) for expert in self.experts], dim=1)
        return torch.sum(gate.unsqueeze(-1) * expert_outputs, dim=1)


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
                 num_energy_points=150,
                 dropout=0.1,
                 global_bg=True,
                 spectrum_readout="gaussian",
                 pred_E0=False,
                 readout_moe_num_experts=0,
                 equivariance_backend="e3nn"):
        super().__init__()
        spectrum_readout = str(spectrum_readout).lower()
        valid_readouts = {"gaussian", "direct"}
        if spectrum_readout not in valid_readouts:
            raise ValueError(
                f"spectrum_readout must be one of {sorted(valid_readouts)}, got {spectrum_readout!r}"
            )
        equivariance_backend = str(equivariance_backend).lower()
        valid_equivariance_backends = {"e3nn", "cueq"}
        if equivariance_backend not in valid_equivariance_backends:
            raise ValueError(
                "equivariance_backend must be one of "
                f"{sorted(valid_equivariance_backends)}, got {equivariance_backend!r}"
            )
        if num_energy_points < 2:
            raise ValueError("num_energy_points must be at least 2")
        self.spectrum_readout = spectrum_readout
        self.equivariance_backend = equivariance_backend
        self.emin = emin
        self.emax = emax
        self.num_energy_points = num_energy_points
        self.max_z = max_z
        self.readout_moe_num_experts = int(readout_moe_num_experts)
        if self.readout_moe_num_experts < 0:
            raise ValueError("readout_moe_num_experts must be non-negative")
        self.register_buffer('spectrum_scale_by_z', torch.ones(max_z + 1))
        self.register_buffer('spectrum_scale_count_by_z', torch.zeros(max_z + 1, dtype=torch.long))
        
        # Store multiplicities for use in forward()
        self.mul_0 = mul_0
        self.mul_1 = mul_1
        self.mul_2 = mul_2
        
        # 1. Embeddings & Irreps
        self.embedding = AtomicEmbedding(max_z, mul_0)
        
        # Define hidden irreps dynamically based on lmax and provided multiplicities
        hidden_list = [(mul_0, "0e")]
        if lmax >= 1 and mul_1 > 0:
            hidden_list.append((mul_1, "1o"))
        if lmax >= 2 and mul_2 > 0:
            hidden_list.append((mul_2, "2e"))
        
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
                equivariance_backend=self.equivariance_backend,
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
                    equivariance_backend=self.equivariance_backend,
                )
             )
             
        # 3. Pooling
        self.pooling = AbsorberQueryAttention(
            irep_in=self.irreps_hidden,
            hidden_dim=mul_0
        )
        
        # 4. Readout Head
        # Dynamically compute readout dimension based on active irreps
        readout_dim = mul_0 + mul_0 + mul_0 # s_a + context + initial absorber embedding
        moe_input_dim = mul_0 + mul_0 # s_a + context
        if lmax >= 1 and mul_1 > 0:
            readout_dim += mul_1
            moe_input_dim += mul_1
        if lmax >= 2 and mul_2 > 0:
            readout_dim += mul_2
            moe_input_dim += mul_2
        
        # Gaussian mode predicts basis coefficients; direct mode predicts one
        # intensity per processed relative-energy bin.
        if self.spectrum_readout == "gaussian":
            n_out = num_basis + 1 if global_bg else num_basis
        else:
            n_out = num_energy_points
        
        self.readout_mlp = nn.Sequential(
            nn.Linear(readout_dim, 256),
            nn.SiLU(),
            nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(256, n_out)
        )
        self.readout_moe = None
        if self.readout_moe_num_experts > 0:
            self.readout_moe = ReadoutMoEAdapter(
                max_z=max_z,
                num_experts=self.readout_moe_num_experts,
                input_dim=moe_input_dim,
                output_dim=n_out,
            )
        # Add dropout after SiLU because dropout scales surviving neurons by 1/(1-p), 
        # so adding it before could cause problems for z<0 values and since SiLU is not bounded
        # the scale of the output is preserved.
        
        self.pred_E0 = pred_E0
        if self.pred_E0:
            e0_readout_dim = readout_dim
            # Separate pooling for E0
            # self.pooling_e0 = AbsorberQueryAttention(
            #     irep_in=self.irreps_hidden,
            #     hidden_dim=mul_0
            # )
            self.e0_readout = nn.Sequential(
                nn.Linear(e0_readout_dim, e0_readout_dim // 2),
                nn.SiLU(),
                nn.Linear(e0_readout_dim // 2, 1)
            )
            # Per-absorber statistics are updated in train.py and stored in checkpoints.
            self.register_buffer('e0_mean_by_z', torch.zeros(max_z + 1))
            self.register_buffer('e0_std_by_z', torch.ones(max_z + 1))
            self.register_buffer('e0_count_by_z', torch.zeros(max_z + 1, dtype=torch.long))

        # Basis
        self.basis = None
        if self.spectrum_readout == "gaussian":
            self.basis = MultiScaleGaussianBasis(
                n_basis=num_basis, emin=emin, emax=emax, scales_ratios=basis_scales, global_bg=global_bg
            )

    def _absorber_z_by_graph(self, data, z, mask, batch, num_graphs):
        stored_z = getattr(data, "absorber_z", None)
        if stored_z is None:
            raise ValueError(
                "data is missing absorber_z; rebuild the processed graph cache with "
                "the current preprocessing code."
            )
        z_abs = stored_z.to(device=z.device).long().view(-1)
        if z_abs.numel() != num_graphs:
            raise ValueError(
                "data.absorber_z must contain one value per graph in the batch, "
                f"got {z_abs.numel()} values for {num_graphs} graphs"
            )
        return z_abs
        
    def forward(self, data, energy_grid=None, return_spectra=False):
        """
        Args:
            data: PyG Data object with pos, z, edge_index, edge_shift,
                  batch, absorber_mask.  ``edge_shift`` carries the
                  Cartesian PBC displacement so that the true edge
                  vector is ``pos[dst] - pos[src] + edge_shift``.
            energy_grid: Optional energy grid used when ``return_spectra`` is True.
            return_spectra: If True, return reconstructed spectra instead of
                  the internal readout tensor. This keeps distributed training on
                  the DDP ``forward`` path instead of calling custom methods on
                  the wrapped module.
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
        h0 = h # for later use in E0 prediction
        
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

        # Dynamic slicing and feature extraction
        mask = data.absorber_mask # [N], `True` for absorber and False for non-absorber atoms
        current_idx = 0
        s_node = None # node/atom scalar features
        v_node = None # node/atom vector features
        t_node = None # node/atom tensor features
        
        for multiplicity, irrep in self.irreps_hidden:
            length = multiplicity * irrep.dim
            feat_slice = h[:, current_idx : current_idx + length]
            
            if irrep.l == 0:
                s_node = feat_slice[mask] # [N_abs, mul_0]
            elif irrep.l == 1:
                v_node = feat_slice.view(-1, multiplicity, 3)[mask] # [N_abs, mul_1, 3]
            elif irrep.l == 2:
                t_node = feat_slice.view(-1, multiplicity, 5)[mask] # [N_abs, mul_2, 5]
                
            current_idx += length

        # Aggregate features across absorbers per graph
        batch_abs = batch[mask]
        num_graphs = h.shape[0] if batch is None else int(batch.max()) + 1 # num_graphs safely
        n_abs = scatter_add(torch.ones_like(batch_abs, dtype=torch.float), batch_abs, dim=0, dim_size=num_graphs).clamp(min=1).unsqueeze(1)
        
        # Invariant norms per atom/node
        readout_parts = []
        moe_parts = []
        
        # Extracting scalar node features
        s_a = scatter_add(s_node, batch_abs, dim=0, dim_size=num_graphs) / n_abs
        readout_parts.append(s_a)
        moe_parts.append(s_a)

        # Direct absorber-identity signal from the initial atomic embedding.
        z_abs0 = scatter_add(h0[mask], batch_abs, dim=0, dim_size=num_graphs) / n_abs
        readout_parts.append(z_abs0)
        
        # Finding absorbers context from attention pooling
        c = self.pooling(h, mask, batch) 
        readout_parts.append(c)
        moe_parts.append(c)
        
        # Computing invariant vector norms from node vector features
        if v_node is not None:
            nv_node = torch.norm(v_node, dim=-1) # [N_absorbers, mul_1]
            norm_v = scatter_add(nv_node, batch_abs, dim=0, dim_size=num_graphs) / n_abs
            readout_parts.append(norm_v)
            moe_parts.append(norm_v)
            
        # Computing invariant tensor norms from node tensor features
        if t_node is not None:
            nt_node = torch.norm(t_node, dim=-1) # [N_absorbers, mul_2]
            norm_t = scatter_add(nt_node, batch_abs, dim=0, dim_size=num_graphs) / n_abs
            readout_parts.append(norm_t)
            moe_parts.append(norm_t)
        
        # Concatenate absorber features with its context
        z_readout = torch.cat(readout_parts, dim=1) 

        # Predict either Gaussian basis coefficients or direct per-bin intensities
        readout = self.readout_mlp(z_readout)
        if self.readout_moe is not None:
            z_abs = self._absorber_z_by_graph(data, z, mask, batch, num_graphs)
            moe_env = torch.cat(moe_parts, dim=1)
            readout = readout + self.readout_moe(moe_env, z_abs)
        
        # Predict edge energy offset if requested
        e0 = None
        if self.pred_E0:
            # Disconnects the E0 head from the rest of the network
            # z_readout already contains all the available invariant features,
            # including the direct absorber-identity signal from h0.
            z_readout_e0 = z_readout.detach()
            e0 = self.e0_readout(z_readout_e0)
            
        if return_spectra:
            return self._spectra_from_readout(readout, data, energy_grid), e0

        return readout, e0

    def _validate_direct_energy_grid(self, spectra, energy_grid):
        if energy_grid is None:
            return
        energy_grid = energy_grid.to(spectra.device)
        if energy_grid.dim() == 1:
            n_energy = energy_grid.size(0)
        elif energy_grid.dim() == 2:
            n_energy = energy_grid.size(1)
            if energy_grid.size(0) not in (1, spectra.size(0)):
                raise ValueError(
                    "batched energy grid first dimension must be 1 or match the "
                    f"number of graphs ({energy_grid.size(0)} != {spectra.size(0)})"
                )
        else:
            raise ValueError(
                f"energy_grid must have shape [N_E] or [B, N_E], got {tuple(energy_grid.shape)}"
            )
        if n_energy != spectra.size(1):
            raise ValueError(
                "direct spectrum readout is tied to model.num_energy_points; "
                f"got energy grid length {n_energy} but readout length is {spectra.size(1)}"
            )

    def _spectra_from_readout(self, readout, data, energy_grid=None):
        if self.spectrum_readout == "direct":
            self._validate_direct_energy_grid(readout, energy_grid)
            return readout
        return self._spectra_from_coeffs(readout, data, energy_grid)

    def _spectra_from_coeffs(self, coeffs, data, energy_grid=None):
        if energy_grid is None:
            energy_grid = getattr(data, "energy", None)
        if energy_grid is None:
            raise ValueError("energy_grid must be provided unless data.energy is present")

        energy_grid = energy_grid.to(coeffs.device) # device guard
        basis_matrix = self.basis(energy_grid)

        if basis_matrix.dim() == 2:
            spectra = torch.matmul(coeffs, basis_matrix.T) # [n_graphs_in_batch, N_E]
        elif basis_matrix.dim() == 3:
            if basis_matrix.size(0) == 1 and coeffs.size(0) > 1:
                basis_matrix = basis_matrix.expand(coeffs.size(0), -1, -1)
            if basis_matrix.size(0) != coeffs.size(0):
                raise ValueError(
                    "batched energy grid first dimension must match the number "
                    f"of graphs ({basis_matrix.size(0)} != {coeffs.size(0)})"
                )
            spectra = torch.einsum("bk,bek->be", coeffs, basis_matrix)
        else:
            raise ValueError(
                f"energy_grid must have shape [N_E] or [B, N_E], got {tuple(energy_grid.shape)}"
            )

        return spectra

    def predict_spectra(self, data, energy_grid=None):
        readout, e0 = self.forward(data)
        spectra = self._spectra_from_readout(readout, data, energy_grid)
        return spectra, e0
