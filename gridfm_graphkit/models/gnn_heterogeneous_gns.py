import torch
from torch import nn
from torch_geometric.nn import HeteroConv, TransformerConv
from gridfm_graphkit.io.registries import MODELS_REGISTRY
from gridfm_graphkit.io.param_handler import get_physics_decoder
from torch_scatter import scatter_add, scatter_mean
from gridfm_graphkit.models.utils import (
    ComputeBranchFlow,
    ComputeNodeInjection,
    ComputeNodeResiduals,
    bound_with_sigmoid,
)
from gridfm_graphkit.datasets.globals import (
    # Bus feature indices
    VM_H,
    VA_H,
    MIN_VM_H,
    MAX_VM_H,
    # Output feature indices
    VM_OUT,
    PG_OUT_GEN,
    # Generator feature indices
    PG_H,
    MIN_PG,
    MAX_PG,
)


class ReducedTransformerConv(nn.Module):
    """Reduced form of a ``TransformerConv`` (``concat=True``, ``beta=True``,
    ``root_weight=True``, no edge features) that keeps the value, gated-root and
    beta terms but drops the query/key projections.

        msg  = aggregate(lin_value(src))     # gather (1 source) or scatter_add
        x_r  = lin_skip(dst)
        beta = sigmoid(lin_beta([msg, x_r, msg - x_r]))
        out  = beta * x_r + (1 - beta) * msg

    Two aggregation modes (select via ``num_dst``):
      * gather  (``num_dst is None``): each destination has exactly ONE source,
        so the attention softmax is constant 1 and lin_query/lin_key are dead.
        This is **bit-exact** to ``TransformerConv`` (used for bus->gen: each gen
        sits on one bus).
      * scatter (``num_dst`` given): a destination may have 0, 1 or many sources
        (used for gen->bus: a bus aggregates its generators). For a destination
        with 0 or 1 source this is still **bit-exact** to ``TransformerConv``
        (0 -> msg=0 -> beta*x_r; 1 -> msg=value). For 2+ sources the messages are
        combined with ``agg``:
          - ``"sum"`` (default): ``scatter_add`` — sums the messages.
          - ``"mean"``: ``scatter_mean`` — averages the messages, closer to
            attention's softmax-weighted mean and invariant to how many
            generators share a bus. Still bit-exact for 0/1-source buses.

    Versus a bare ``Linear`` on ``src``, this restores the gated root term
    ``lin_skip(dst)`` + beta, so single-source contributions match attention
    exactly. Versus full attention it removes only the provably-dead q/k weights.
    """

    def __init__(
        self,
        in_src: int,
        in_dst: int,
        out_channels: int,
        agg: str = "sum",
    ) -> None:
        super().__init__()
        if agg not in ("sum", "mean"):
            raise ValueError(f"Unknown agg '{agg}'; expected 'sum' or 'mean'.")
        self.agg = agg
        self.lin_value = nn.Linear(in_src, out_channels, bias=True)
        self.lin_skip = nn.Linear(in_dst, out_channels, bias=True)
        self.lin_beta = nn.Linear(3 * out_channels, 1, bias=False)

    def forward(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        index: torch.Tensor,
        num_dst: int | None = None,
    ) -> torch.Tensor:
        """src: source-node features [N_src, in_src]; dst: destination-node
        features [N_dst, in_dst]; index: per-edge mapping. With ``num_dst is
        None`` (gather) ``index`` gives each destination's single source
        [N_dst]; otherwise (scatter) ``index`` gives each source's destination
        [N_src] and messages are summed into ``num_dst`` destinations."""
        val = self.lin_value(src)
        if num_dst is None:
            msg = val.index_select(0, index)
        elif self.agg == "mean":
            # average over the sources of each destination; empty destinations
            # (no source) stay 0, single-source ones equal the value (bit-exact).
            msg = scatter_mean(val, index, dim=0, dim_size=num_dst)
        else:
            msg = scatter_add(val, index, dim=0, dim_size=num_dst)
        x_r = self.lin_skip(dst)
        beta = torch.sigmoid(self.lin_beta(torch.cat([msg, x_r, msg - x_r], dim=-1)))
        return beta * x_r + (1 - beta) * msg


@MODELS_REGISTRY.register("GNS_heterogeneous")
class GNS_heterogeneous(nn.Module):
    """
    Heterogeneous version of your Transformer-based GNN for buses and generators.
    - Expects node features as dict: x_dict = {"bus": Tensor[num_bus, bus_feat], "gen": Tensor[num_gen, gen_feat]}
    - Expects edge_index_dict and edge_attr_dict with keys:
        ("bus","connects","bus"), ("gen","connected_to","bus"), ("bus","connected_to","gen")
      (edge_attr only needed for bus-bus currently; other relations can be None)
    - Keeps the physics residual idea but splits it into bus-step and gen-step residuals.
    """

    def __init__(self, args) -> None:
        super().__init__()
        self.num_layers = args.model.num_layers
        self.hidden_dim = args.model.hidden_size
        self.input_bus_dim = args.model.input_bus_dim
        self.input_gen_dim = args.model.input_gen_dim
        self.output_bus_dim = args.model.output_bus_dim
        self.output_gen_dim = args.model.output_gen_dim
        self.edge_dim = args.model.edge_dim
        self.heads = args.model.attention_head
        self.task = args.task.task_name
        self.dropout = getattr(args.model, "dropout", 0.0)
        # How to pass messages on the gen<->bus relations. The mode name spells
        # out the DIRECTION that is replaced by a ReducedTransformerConv (value +
        # gated root + beta, dropping only the dead query/key projections):
        #   "attention" (default): TransformerConv on both relations (original).
        #   "bus2gen_linear": ReducedTransformerConv on the bus->gen direction
        #       only (gather); gen->bus keeps TransformerConv. This linearizes the
        #       DEGENERATE direction (each gen has exactly one source bus, so the
        #       bus->gen softmax is constant 1), so it is ~lossless and cheap.
        #   "linear": ReducedTransformerConv on both directions.
        # Legacy alias (deprecated): "bus_linear" -> "bus2gen_linear".
        # NOTE: a "gen2bus_linear" mode (reduce ONLY gen->bus, keep attention on
        # the degenerate bus->gen) was removed — it linearizes the meaningful
        # direction while keeping attention where it is useless (backwards), so it
        # has no practical use. The gen->bus reduction still exists as part of
        # "linear" (and its sum/mean aggregation is set by `gen_bus_agg`).
        # Degeneracy / equivalence: each gen has a single source bus, so the
        # bus->gen softmax is constant 1 -> its reduced form is bit-exact to
        # attention. The gen->bus direction (used by "linear") is bit-exact too
        # for buses with 0/1 gen; only buses with 2+ gens differ (scatter sum/mean
        # vs attention's softmax-weighted mean). NOTE: switching modes changes the
        # parameter set, so checkpoints are not interchangeable across modes.
        _LEGACY = {"bus_linear": "bus2gen_linear"}
        _mode = getattr(args.model, "gen_bus_message", "attention")
        self.gen_bus_message = _LEGACY.get(_mode, _mode)
        if self.gen_bus_message not in (
            "attention",
            "bus2gen_linear",
            "linear",
        ):
            raise ValueError(
                f"Unknown gen_bus_message '{self.gen_bus_message}'; expected "
                "'attention', 'bus2gen_linear', or 'linear' "
                "(legacy 'bus_linear' also accepted).",
            )
        # Per-direction flags derived from the mode. Names describe the message
        # direction: gen_to_bus_linear -> gen->bus reduced; bus_to_gen_linear ->
        # bus->gen reduced.
        self.gen_to_bus_linear = self.gen_bus_message == "linear"
        self.bus_to_gen_linear = self.gen_bus_message in ("bus2gen_linear", "linear")

        # How to combine multiple generators' messages onto a shared bus in the
        # reduced gen->bus path: "sum" (scatter_add, default, original behavior)
        # or "mean" (scatter_mean, averages the gens — closer to attention's
        # softmax-weighted mean and invariant to gen count per bus). Only affects
        # buses with 2+ gens; bit-exact to "sum" otherwise. No effect in
        # "attention"/"bus2gen_linear" modes (gen->bus is not reduced there).
        self.gen_bus_agg = getattr(args.model, "gen_bus_agg", "sum")
        if self.gen_bus_agg not in ("sum", "mean"):
            raise ValueError(
                f"Unknown gen_bus_agg '{self.gen_bus_agg}'; expected 'sum' or 'mean'.",
            )

        # projections for each node type
        self.input_proj_bus = nn.Sequential(
            nn.Linear(self.input_bus_dim, self.hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )

        self.input_proj_gen = nn.Sequential(
            nn.Linear(self.input_gen_dim, self.hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )

        self.input_proj_edge = nn.Sequential(
            nn.Linear(self.edge_dim, self.hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )

        # a small physics MLP that will take residuals (real, imag) and return a correction
        self.physics_mlp = nn.Sequential(
            nn.Linear(2, self.hidden_dim * self.heads),
            nn.LeakyReLU(),
        )

        # Build hetero layers: HeteroConv of TransformerConv per relation
        self.layers = nn.ModuleList()
        self.norms_bus = nn.ModuleList()
        self.norms_gen = nn.ModuleList()
        # Linear message projections for the "linear" gen<->bus mode (unused in
        # "attention" mode). One per layer to mirror the per-layer convs.
        self.gen_to_bus_lin = nn.ModuleList()
        self.bus_to_gen_lin = nn.ModuleList()
        for i in range(self.num_layers):
            # in-channels depend on whether it is first layer (hidden_dim) or subsequent (hidden_dim * heads)
            in_bus = self.hidden_dim if i == 0 else self.hidden_dim * self.heads
            in_gen = self.hidden_dim if i == 0 else self.hidden_dim * self.heads
            out_dim = self.hidden_dim  # TransformerConv will output hidden_dim (per head reduction in HeteroConv call)

            # relation -> conv module mapping. The bus<->bus relation always uses
            # edge-conditioned attention; the gen<->bus relations only get a
            # TransformerConv in "attention" mode.
            conv_dict = {
                ("bus", "connects", "bus"): TransformerConv(
                    in_bus,
                    out_dim,
                    heads=self.heads,
                    edge_dim=self.hidden_dim,
                    dropout=self.dropout,
                    beta=True,
                ),
            }
            if not self.gen_to_bus_linear:
                conv_dict[("gen", "connected_to", "bus")] = TransformerConv(
                    in_gen,
                    out_dim,
                    heads=self.heads,
                    dropout=self.dropout,
                    beta=True,
                )
            else:
                # gen->bus: reduced TransformerConv with scatter_add over the
                # gens of each bus (value + gated root + beta). Bit-exact to
                # attention for buses with 0/1 gen; sums messages for 2+ gens.
                self.gen_to_bus_lin.append(
                    ReducedTransformerConv(
                        in_gen,
                        in_bus,
                        out_dim * self.heads,
                        agg=self.gen_bus_agg,
                    ),
                )

            if not self.bus_to_gen_linear:
                conv_dict[("bus", "connected_to", "gen")] = TransformerConv(
                    in_bus,
                    out_dim,
                    heads=self.heads,
                    dropout=self.dropout,
                    beta=True,
                )
            else:
                # bus->gen: each gen has exactly one source bus (degenerate
                # attention). Reduced TransformerConv via gather is bit-exact to
                # attention while dropping the dead query/key projections.
                self.bus_to_gen_lin.append(
                    ReducedTransformerConv(
                        in_bus,
                        in_gen,
                        out_dim * self.heads,
                    ),
                )

            hetero_conv = HeteroConv(conv_dict, aggr="sum")
            self.layers.append(hetero_conv)

            # Norms for node representations (note: after HeteroConv each node type will have size out_dim * heads)
            self.norms_bus.append(nn.LayerNorm(out_dim * self.heads))
            self.norms_gen.append(nn.LayerNorm(out_dim * self.heads))

        # Separate shared MLPs to produce final bus/gen outputs (predictions y)
        self.mlp_bus = nn.Sequential(
            nn.Linear(self.hidden_dim * self.heads, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_dim, self.output_bus_dim),
        )

        self.mlp_gen = nn.Sequential(
            nn.Linear(self.hidden_dim * self.heads, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_dim, self.output_gen_dim),
        )

        # mask param (kept similar to your original)
        self.activation = nn.LeakyReLU()
        max_admittance_magnitude = getattr(args.model, "max_admittance_magnitude", None)
        self.branch_flow_layer = ComputeBranchFlow(
            max_admittance_magnitude=max_admittance_magnitude,
        )
        self.node_injection_layer = ComputeNodeInjection()
        self.node_residuals_layer = ComputeNodeResiduals()
        self.physics_decoder = get_physics_decoder(args)

        # In StateEstimation, the gen output head, physics_mlp, and the gen
        # branch of the final hetero conv layer never contribute to the loss.
        # Freeze those parameters so DDP doesn't reject them as unused. The
        # modules stay on the model so existing checkpoints still load.
        if self.task == "StateEstimation":
            for p in self.mlp_gen.parameters():
                p.requires_grad = False
            for p in self.physics_mlp.parameters():
                p.requires_grad = False
            last = self.num_layers - 1
            for p in self.norms_gen[last].parameters():
                p.requires_grad = False
            if not self.bus_to_gen_linear:
                last_conv = self.layers[last].convs[("bus", "connected_to", "gen")]
                for p in last_conv.parameters():
                    p.requires_grad = False
            else:  # bus->gen is linear: freeze its message projection instead
                for p in self.bus_to_gen_lin[last].parameters():
                    p.requires_grad = False

        # container for monitoring residual norms per layer and type
        self.layer_residuals = {}

    def forward(self, x_dict, edge_index_dict, edge_attr_dict, mask_dict):
        """
        x_dict: {"bus": Tensor[num_bus, bus_feat], "gen": Tensor[num_gen, gen_feat]}
        edge_index_dict: keys like ("bus","connects","bus"), ("gen","connected_to","bus"), ("bus","connected_to","gen")
        edge_attr_dict: same keys -> edge attributes (bus-bus requires G,B)
        batch_dict: dict mapping node types to batch tensors (if using batching). Not used heavily here but kept for API parity.
        mask: optional mask per node (applies when computing residuals)
        """

        self.layer_residuals = {}

        # 1) initial projections
        h_bus = self.input_proj_bus(x_dict["bus"])  # [num_bus, hidden_dim]
        h_gen = self.input_proj_gen(x_dict["gen"])  # [num_gen, hidden_dim]

        num_bus = x_dict["bus"].size(0)
        _, gen_to_bus_index = edge_index_dict[("gen", "connected_to", "bus")]
        bus_edge_index = edge_index_dict[("bus", "connects", "bus")]
        bus_edge_attr = edge_attr_dict[("bus", "connects", "bus")]

        edge_attr_proj_dict = {}
        for key, edge_attr in edge_attr_dict.items():
            if edge_attr is not None:
                edge_attr_proj_dict[key] = self.input_proj_edge(edge_attr)
            else:
                edge_attr_proj_dict[key] = None

        bus_mask = mask_dict["bus"][:, VM_H : VA_H + 1]
        gen_mask = mask_dict["gen"][:, : (PG_H + 1)]
        bus_fixed = x_dict["bus"][:, VM_H : VA_H + 1]
        gen_fixed = x_dict["gen"][:, : (PG_H + 1)]

        # iterate layers
        for i, conv in enumerate(self.layers):
            out_dict = conv(
                {"bus": h_bus, "gen": h_gen},
                edge_index_dict,
                edge_attr_proj_dict,
            )
            out_bus = out_dict["bus"]  # [Nb, hidden_dim * heads]
            if self.gen_to_bus_linear:
                # gen->bus message: reduced TransformerConv (scatter_add of gens
                # onto buses); HeteroConv did not run this relation. Added to the
                # bus-bus output, mirroring HeteroConv's per-relation sum.
                out_bus = out_bus + self.gen_to_bus_lin[i](
                    h_gen,
                    h_bus,
                    gen_to_bus_index,
                    num_bus,
                )
            if self.bus_to_gen_linear:
                # bus->gen message: reduced TransformerConv (gather each gen's
                # single source bus), combined with the gen's own features.
                out_gen = self.bus_to_gen_lin[i](
                    h_bus,
                    h_gen,
                    gen_to_bus_index,
                )
            else:
                out_gen = out_dict["gen"]  # [Ng, hidden_dim * heads]

            out_bus = self.activation(self.norms_bus[i](out_bus))
            out_gen = self.activation(self.norms_gen[i](out_gen))

            # skip connection
            h_bus = h_bus + out_bus if out_bus.shape == h_bus.shape else out_bus
            h_gen = h_gen + out_gen if out_gen.shape == h_gen.shape else out_gen

            # Decode bus and generator predictions
            bus_temp = self.mlp_bus(h_bus)  # [Nb, 2]  -> Vm, Va
            gen_temp = self.mlp_gen(h_gen)  # [Ng, 1]  -> Pg

            if self.task == "StateEstimation":
                if i == self.num_layers - 1:
                    Pft, Qft = self.branch_flow_layer(
                        bus_temp,
                        bus_edge_index,
                        bus_edge_attr,
                    )
                    P_in, Q_in = self.node_injection_layer(
                        Pft,
                        Qft,
                        bus_edge_index,
                        num_bus,
                    )
                    output_temp = self.physics_decoder(
                        P_in,
                        Q_in,
                        bus_temp,
                        x_dict["bus"],
                        None,
                        None,
                    )

            else:
                bus_temp = torch.where(bus_mask, bus_temp, bus_fixed)
                gen_temp = torch.where(gen_mask, gen_temp, gen_fixed)

                if self.task == "OptimalPowerFlow":
                    bus_temp[:, VM_OUT] = bound_with_sigmoid(
                        bus_temp[:, VM_OUT],
                        x_dict["bus"][:, MIN_VM_H],
                        x_dict["bus"][:, MAX_VM_H],
                    )
                    gen_temp[:, PG_OUT_GEN] = bound_with_sigmoid(
                        gen_temp[:, PG_OUT_GEN],
                        x_dict["gen"][:, MIN_PG],
                        x_dict["gen"][:, MAX_PG],
                    )

                Pft, Qft = self.branch_flow_layer(
                    bus_temp,
                    bus_edge_index,
                    bus_edge_attr,
                )
                P_in, Q_in = self.node_injection_layer(
                    Pft,
                    Qft,
                    bus_edge_index,
                    num_bus,
                )
                agg_bus = scatter_add(
                    gen_temp.squeeze(),
                    gen_to_bus_index,
                    dim=0,
                    dim_size=num_bus,
                )
                output_temp = self.physics_decoder(
                    P_in,
                    Q_in,
                    bus_temp,
                    x_dict["bus"],
                    agg_bus,
                    mask_dict,
                )
                residual_P, residual_Q = self.node_residuals_layer(
                    P_in,
                    Q_in,
                    output_temp,
                    x_dict["bus"],
                )

                bus_residuals = torch.stack([residual_P, residual_Q], dim=-1)

                # Save and project residuals to latent space
                self.layer_residuals[i] = torch.linalg.norm(
                    bus_residuals,
                    dim=-1,
                ).mean()
                h_bus = h_bus + self.physics_mlp(bus_residuals)

        return {"bus": output_temp, "gen": gen_temp}
