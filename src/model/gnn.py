import torch
import torch.nn as nn
from e3nn import o3
from torch_scatter import scatter_add

from src.model import (
    MultiScaleGaussianBasis,
    AtomicEmbedding,
    InteractionBlock,
    AbsorberQueryAttention,
    ReadoutMoEHead,
)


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
                 pred_E0_target="energy_origin",
                 readout_moe_num_experts=1,
                 num_core_levels=0,
                 core_level_emb_dim=8,
                 equivariance_backend="e3nn"):
        super().__init__()

        spectrum_readout = str(spectrum_readout).lower()
        if spectrum_readout not in {"gaussian", "direct"}:
            raise ValueError(
                f"spectrum_readout must be one of {['gaussian', 'direct']}, got {spectrum_readout!r}"
            )

        self.equivariance_backend = str(equivariance_backend).lower()
        if self.equivariance_backend not in {"e3nn", "cueq"}:
            raise ValueError(
                "equivariance_backend must be one of "
                f"{['cueq', 'e3nn']}, got {self.equivariance_backend!r}"
            )

        if pred_E0_target.lower() not in {"e0", "energy_origin"}:
            raise ValueError(
                "pred_E0_target must be either 'E0' or 'energy_origin', "
                f"got {pred_E0_target!r}"
            )
        self.pred_E0_target = "E0" if pred_E0_target.lower() == "e0" else "energy_origin"
        self.register_buffer(
            'pred_E0_target_id',
            torch.tensor(0 if self.pred_E0_target == "E0" else 1, dtype=torch.long),
        )
        
        self.spectrum_readout = spectrum_readout
        emin = float(emin)
        emax = float(emax)
        if emax <= emin:
            raise ValueError(f"emax must be greater than emin, got {emin} to {emax}")
        if self.pred_E0_target == "energy_origin":
            emax = emax - emin
            emin = 0.0
        self.emin = emin
        self.emax = emax
        self.num_energy_points = num_energy_points
        self.max_z = max_z
        self.readout_moe_num_experts = int(readout_moe_num_experts)
        self.num_core_levels = int(num_core_levels or 0)
        self.core_level_emb_dim = int(core_level_emb_dim or 0)
        scale_shape = (max_z + 1, max(1, self.num_core_levels))
        self.register_buffer('spectrum_scale_by_z_core', torch.ones(scale_shape))
        self.register_buffer('spectrum_scale_count_by_z_core', torch.zeros(scale_shape, dtype=torch.long))
        support_shape = scale_shape + (self.num_energy_points,)
        self.register_buffer(
            'energy_support_count_by_z_core',
            torch.zeros(support_shape, dtype=torch.long),
        )
        
        # Store multiplicities for use in forward()
        self.mul_0 = mul_0
        self.mul_1 = mul_1
        self.mul_2 = mul_2
        
        # 1. Embeddings & Irreps
        self.embedding = AtomicEmbedding(max_z, mul_0)
        if self.num_core_levels > 0:
            self.core_level_embedding = nn.Embedding(self.num_core_levels, self.core_level_emb_dim)
            self.core_level_to_node = nn.Sequential(
                nn.Linear(self.core_level_emb_dim, mul_0),
                nn.SiLU(),
                nn.Linear(mul_0, mul_0),
            )
        else:
            self.core_level_embedding = None
            self.core_level_to_node = None
        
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
        if self.num_core_levels > 0:
            readout_dim += self.core_level_emb_dim
        if lmax >= 1 and mul_1 > 0:
            readout_dim += mul_1
        if lmax >= 2 and mul_2 > 0:
            readout_dim += mul_2
        
        # Gaussian mode predicts basis coefficients; direct mode predicts one
        # intensity per processed relative-energy bin.
        if self.spectrum_readout == "gaussian":
            n_out = num_basis + 1 if global_bg else num_basis
        else:
            n_out = num_energy_points
        
        self.readout_moe = ReadoutMoEHead(
            max_z=max_z,
            num_experts=self.readout_moe_num_experts,
            input_dim=readout_dim,
            output_dim=n_out,
            dropout=dropout,
        )

        self.pred_E0 = pred_E0
        if self.pred_E0:
            # Predict the configured scalar target as a z-score and convert it
            # back with per-(Z, core-level) statistics stored in the checkpoint.
            e0_readout_dim = readout_dim
            self.e0_readout = nn.Sequential(
                nn.Linear(e0_readout_dim, e0_readout_dim // 2),
                nn.SiLU(),
                nn.Linear(e0_readout_dim // 2, 1)
            )
            stat_shape = (max_z + 1, max(1, self.num_core_levels))
            self.register_buffer('e0_mean_by_z_core', torch.zeros(stat_shape))
            self.register_buffer('e0_std_by_z_core', torch.ones(stat_shape))
            self.register_buffer('e0_count_by_z_core', torch.zeros(stat_shape, dtype=torch.long))

        # Basis
        self.basis = None
        if self.spectrum_readout == "gaussian":
            self.basis = MultiScaleGaussianBasis(
                n_basis=num_basis, emin=self.emin, emax=self.emax, scales_ratios=basis_scales, global_bg=global_bg
            )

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
        z = data.z
             
        pos = data.pos # (N, 3)
        edge_index = data.edge_index # (2, N_edges)
        batch = data.batch # (N,)
        mask = data.absorber_mask # [N], `True` for absorber and False for non-absorber atoms
        num_graphs = int(batch.max()) + 1
        
        # Embed
        h_atomic = self.embedding(z) # (N, mul_0)
        h = h_atomic
        core_level_emb = None
        if self.num_core_levels > 0:
            core_level = data.core_level.to(device=batch.device).long().view(-1)
            core_level_emb = self.core_level_embedding(core_level)
            core_level_node = self.core_level_to_node(core_level_emb)
            h = h_atomic.clone()
            h[mask] = h[mask] + core_level_node[batch[mask]]
        h0 = h_atomic # direct absorber identity from the unconditioned atomic embedding
        
        # Edge attributes  (PBC-aware)
        edge_src, edge_dst = edge_index # edge_src and edge_dst are of shape (N_edges,)
        edge_shift = data.edge_shift # (N_edges, 3)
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
        n_abs = scatter_add(torch.ones_like(batch_abs, dtype=torch.float), batch_abs, dim=0, dim_size=num_graphs).clamp(min=1).unsqueeze(1)
        
        # Invariant norms per atom/node
        readout_parts = []
        
        # Extracting scalar node features
        s_a = scatter_add(s_node, batch_abs, dim=0, dim_size=num_graphs) / n_abs
        readout_parts.append(s_a)

        # Direct absorber-identity signal from the initial atomic embedding.
        z_abs0 = scatter_add(h0[mask], batch_abs, dim=0, dim_size=num_graphs) / n_abs
        readout_parts.append(z_abs0)

        if core_level_emb is not None:
            readout_parts.append(core_level_emb)
        
        # Finding absorbers context from attention pooling
        c = self.pooling(h, mask, batch) 
        readout_parts.append(c)
        
        # Computing invariant vector norms from node vector features
        if v_node is not None:
            nv_node = torch.norm(v_node, dim=-1) # [N_absorbers, mul_1]
            norm_v = scatter_add(nv_node, batch_abs, dim=0, dim_size=num_graphs) / n_abs
            readout_parts.append(norm_v)
            
        # Computing invariant tensor norms from node tensor features
        if t_node is not None:
            nt_node = torch.norm(t_node, dim=-1) # [N_absorbers, mul_2]
            norm_t = scatter_add(nt_node, batch_abs, dim=0, dim_size=num_graphs) / n_abs
            readout_parts.append(norm_t)
        
        # Concatenate absorber features with its context
        z_readout = torch.cat(readout_parts, dim=1) 

        # Predict either Gaussian basis coefficients or direct per-bin intensities
        z_abs = data.absorber_z.to(device=z.device).long().view(-1)
        readout = self.readout_moe(z_readout, z_abs)
        
        # Predict the configured absolute-energy scalar if requested.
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
