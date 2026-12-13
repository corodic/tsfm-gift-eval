"""Architecture specs of the learned models: one JSON config per model, in model/configs/<id>.json.

A config holds the global sizes (`Sizes`) and an ordered list of blocks (`BLOCK_TYPES`). `describe`
checks a config, follows the tensor shapes through the blocks, counts the parameters, and returns the
graph that the model lab draws (`python -m app`): each block opens on its own graph, down to the
Linear layers.

The counts follow the PyTorch modules that each block stands for: nn.Linear with bias, nn.LayerNorm
with a weight and a bias, nn.MultiheadAttention (4 d² + 4 d), and SwiGLU without bias. model/tsfm.py
builds the modules from the same config; tests/test_config_bridge.py verifies exact parity.
"""

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import Field, dataclass, field, fields
from typing import ClassVar, Literal, Protocol

from model.baselines import QUANTILE_LEVELS

type Kind = Literal["embed", "attention", "mlp", "norm", "output", "op"]
type Value = int | bool | str

N_QUANTILES = len(QUANTILE_LEVELS)
# Parameter kinds in data-flow order; "op" nodes have no parameters.
KINDS: tuple[Kind, ...] = ("embed", "attention", "mlp", "norm", "output")
# Config keys that describe the model but are not sizes.
META_KEYS = frozenset({"name", "description", "parent", "blocks", "training"})


@dataclass(frozen=True)
class FieldSpec:
    label: str
    minimum: int | None = None
    maximum: int | None = None
    choices: tuple[str, ...] = ()
    hint: str = ""


def int_field(label: str, default: int, minimum: int, maximum: int, hint: str = "") -> int:
    return field(default=default, metadata={"spec": FieldSpec(label, minimum, maximum, hint=hint)})


def bool_field(label: str, default: bool, hint: str = "") -> bool:
    return field(default=default, metadata={"spec": FieldSpec(label, hint=hint)})


def choice_field[T: str](label: str, default: T, choices: tuple[T, ...], hint: str = "") -> T:
    return field(default=default, metadata={"spec": FieldSpec(label, choices=choices, hint=hint)})


@dataclass(frozen=True)
class Sizes:
    context_length: int = int_field("Context length", 2048, 32, 16384, "Steps of history that the model reads.")
    patch_length: int = int_field("Patch length", 32, 1, 512, "Steps in one patch, so in one token.")
    d_model: int = int_field("Model width", 256, 8, 4096, "Numbers in one token (d_model).")
    max_horizon: int = int_field("Max horizon", 900, 1, 4096, "Longest forecast in steps. GIFT-Eval goes to 900.")

    @property
    def tokens(self) -> int:
        return math.ceil(self.context_length / self.patch_length)


@dataclass(frozen=True)
class Flow:
    """What enters a block: the series until the patch embedding, then tokens."""

    tokens: int = 0
    future_tokens: int = 0
    scaled: bool = False

    @property
    def length(self) -> int:
        return self.tokens + self.future_tokens

    def dims(self, sizes: Sizes) -> str:
        if self.tokens == 0:
            return f"B × {sizes.context_length}"
        return f"B × {self.length} × {sizes.d_model}"


@dataclass(frozen=True)
class Skip:
    """A residual edge: it leaves the edge that enters `source` and joins `target`."""

    source: str
    target: str
    label: str = "x"
    params: int = 0  # a Linear projection on the skip, as in a TimesFM residual block
    kind: Kind = "op"


@dataclass(frozen=True)
class Node:
    key: str
    label: str
    kind: Kind
    dims: str  # shape of the output
    params: int = 0  # of one copy when repeat > 1
    sub: str = ""
    doc: str = ""
    symbol: str = ""  # drawn as a circle with this symbol, such as "+"
    detached: bool = False  # a parameter table with no input edge
    repeat: int = 1
    graph: "Graph | None" = None


@dataclass(frozen=True)
class Graph:
    rows: tuple[tuple[Node, ...], ...]  # the nodes of a row sit side by side
    dims_in: str
    dims_out: str
    skips: tuple[Skip, ...] = ()


def linear(key: str, label: str, n_in: int, n_out: int, kind: Kind, dims: str, *, bias: bool = True) -> Node:
    sub = f"{n_in} → {n_out}" if bias else f"{n_in} → {n_out}, no bias"
    return Node(key, label, kind, dims, params=n_in * n_out + (n_out if bias else 0), sub=sub)


def layer_norm(key: str, width: int, dims: str, label: str = "LayerNorm") -> Node:
    return Node(key, label, "norm", dims, params=2 * width, sub=f"scale and shift of {width}")


def rms_norm(key: str, width: int, dims: str, label: str = "RMSNorm") -> Node:
    return Node(key, label, "norm", dims, params=width, sub=f"scale of {width}")


def operation(key: str, label: str, dims: str, sub: str = "", symbol: str = "") -> Node:
    return Node(key, label, "op", dims, sub=sub, symbol=symbol)


def group(key: str, label: str, kind: Kind, graph: Graph, sub: str = "", doc: str = "", repeat: int = 1) -> Node:
    """A node that opens on `graph`; its parameters are the sum of the graph's, skips included."""
    params = sum(child.params * child.repeat for row in graph.rows for child in row)
    params += sum(skip.params for skip in graph.skips)
    return Node(key, label, kind, graph.dims_out, params=params, sub=sub, doc=doc, repeat=repeat, graph=graph)


def chain(*nodes: Node) -> tuple[tuple[Node, ...], ...]:
    return tuple((node,) for node in nodes)


class Block(Protocol):
    type_name: ClassVar[str]
    label: ClassVar[str]
    kind: ClassVar[Kind]
    doc: ClassVar[str]

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]: ...

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]: ...


@dataclass(frozen=True)
class Scaler:
    type_name: ClassVar[str] = "scaler"
    label: ClassVar[str] = "Scaler"
    kind: ClassVar[Kind] = "norm"
    doc: ClassVar[str] = "Divides each window by its own scale."
    method: Literal["mean_abs", "standard", "robust", "causal"] = choice_field(
        "Statistic",
        "mean_abs",
        ("mean_abs", "standard", "robust", "causal"),
        "mean_abs: mean |x|. standard: mean and std. robust: median and IQR. "
        "causal: running mean and std, no look-ahead.",
    )
    jump: bool = bool_field(
        "Scale jump",
        False,
        "causal only: each token reads log(σⱼ/σⱼ₋₁) and (μⱼ−μⱼ₋₁)/σⱼ.",
    )

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        if self.jump and self.method != "causal":
            return ["the scale jump needs the causal statistic: the others give one scale per window."]
        return []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        dims = flow.dims(sizes)
        per_patch = f"B × {sizes.tokens} × 1"
        statistics, divide = {
            "mean_abs": (
                (Node("scale", "Scale s", "norm", "B × 1", sub="mean |x| of observed steps"),),
                operation("divide", "x / s", dims, symbol="÷"),
            ),
            "standard": (
                (
                    Node("mean", "Mean μ", "norm", "B × 1", sub="of observed steps"),
                    Node("std", "Std σ", "norm", "B × 1", sub="of observed steps"),
                ),
                operation("divide", "(x − μ) / σ", dims, symbol="÷"),
            ),
            "robust": (
                (
                    Node("median", "Median", "norm", "B × 1", sub="of observed steps"),
                    Node("iqr", "IQR / 1.349", "norm", "B × 1", sub="the std when the IQR is 0"),
                ),
                operation("divide", "(x − median) / IQR", dims, symbol="÷"),
            ),
            "causal": (
                (
                    Node("mean", "Running mean μⱼ", "norm", per_patch, sub="steps up to patch j"),
                    Node("std", "Running std σⱼ", "norm", per_patch, sub="steps up to patch j"),
                ),
                operation("divide", "(x − μⱼ) / σⱼ, per patch", dims, symbol="÷"),
            ),
        }[self.method]
        rows: tuple[tuple[Node, ...], ...] = (statistics, (divide,))
        if self.jump:
            jump = Node(
                "jump",
                "Linear scale jump",
                "embed",
                f"B × {sizes.tokens} × {sizes.d_model}",
                params=3 * sizes.d_model,
                sub="2 → d, added to each token",
                detached=True,
            )
            rows += ((jump,),)
        graph = Graph(rows, dims, dims, (Skip(statistics[0].key, "divide"),))
        sub = {"mean_abs": "mean |x|", "standard": "mean and std", "robust": "median and IQR"}.get(
            self.method, "mean and std up to each patch"
        )
        return group(key, self.label, self.kind, graph, sub, self.doc), Flow(flow.tokens, flow.future_tokens, True)


@dataclass(frozen=True)
class PatchEmbed:
    type_name: ClassVar[str] = "patch_embed"
    label: ClassVar[str] = "Patch embedding"
    kind: ClassVar[Kind] = "embed"
    doc: ClassVar[str] = "Cuts the context into patches of P steps."
    observed_mask: bool = bool_field("Observed mask", True, "Add a 0/1 channel that marks the missing steps.")
    hidden: int = int_field("Hidden width", 0, 0, 16384, "0: one Linear layer. Above 0: a residual MLP, as in TimesFM.")
    conv_channels: int = int_field(
        "Conv channels",
        0,
        0,
        64,
        "0: none. Above 0: a Conv1d stem with C channels. Its channels join each patch.",
    )
    conv_kernel: int = int_field("Conv kernel", 7, 1, 63, "Steps that the first Conv1d reads. Use an odd number.")
    multipatch: bool = bool_field(
        "Patch per step length",
        False,
        "One embedding per patch size: 8, 16 or 32. The step length picks the size. "
        "Sizes: patch 32, context 2048, horizon 512.",
    )
    coprime_patches: Literal["", "7", "7,25", "15,25", "7,15,25"] = choice_field(
        "Coprime patches",
        "",
        ("", "7", "7,25", "15,25", "7,15,25"),
        "Extra coprime patch widths. An MLP fuses them with the base patch.",
    )

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        problems = []
        if self.conv_channels and self.conv_kernel % 2 == 0:
            problems.append(f"use an odd conv kernel, not {self.conv_kernel}.")
        if self.multipatch and (sizes.patch_length, sizes.context_length, sizes.max_horizon) != (32, 2048, 512):
            problems.append("a patch per step length needs patch 32, context 2048 and horizon 512.")
        return problems

    def _embedding(self, patch: int, width: int, tokens: int) -> Node:
        """The embedding of another patch size of a multi-patch model, as one parameter table."""
        n_in = (2 if self.observed_mask else 1) * patch
        params = n_in * width + width
        if self.hidden:
            params = n_in * self.hidden + self.hidden + self.hidden * width + width + n_in * width + width
        sub = "daily and longer steps" if patch == 8 else "10-minute to 6-hour steps"
        dims = f"B × {tokens} × {width}"
        return Node(f"embed{patch}", f"Embedding for P = {patch}", "embed", dims, params=params, sub=sub, detached=True)

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        patch, width, tokens = sizes.patch_length, sizes.d_model, sizes.tokens
        padded = tokens * patch
        steps: list[Node] = []
        if padded > sizes.context_length:
            pad = padded - sizes.context_length
            steps.append(operation("pad", "Pad left", f"B × {padded}", sub=f"{pad} masked steps"))
        channels, kernel = self.conv_channels, self.conv_kernel
        if channels:
            hidden_dims, conv_dims = f"B × 16 × {padded}", f"B × {channels} × {padded}"
            steps += [
                Node("conv1", f"Conv1d 2 → 16, kernel {kernel}", "embed", hidden_dims, params=32 * kernel + 16),
                operation("conv_act", "SiLU", hidden_dims),
                Node("conv2", f"Conv1d 16 → {channels}", "embed", conv_dims, params=17 * channels, sub="0 on missing"),
            ]
        steps.append(operation("unfold", "Unfold", f"B × {tokens} × {patch}", sub=f"{tokens} patches of {patch} steps"))
        n_in = patch
        if self.observed_mask:
            n_in = 2 * patch
            mask_dims = f"B × {tokens} × {n_in}"
            steps.append(operation("mask", "Concat observed mask", mask_dims, sub="1 = observed, 0 = missing"))
        if channels:
            n_in += channels * patch
            cat_dims = f"B × {tokens} × {n_in}"
            steps.append(operation("conv_cat", "Concat conv channels", cat_dims, sub=f"{channels} per step"))
        out = f"B × {tokens} × {width}"
        skips: tuple[Skip, ...] = ()
        if self.hidden:
            inner = f"B × {tokens} × {self.hidden}"
            steps += [
                linear("hidden", "Linear hidden", n_in, self.hidden, "embed", inner),
                operation("act", "SiLU", inner),
                linear("proj", "Linear out", self.hidden, width, "embed", out),
                operation("add", "Add", out, symbol="+"),
            ]
            skips = (Skip("hidden", "add", f"Linear {n_in} → {width}", n_in * width + width, "embed"),)
        else:
            steps.append(linear("proj", "Linear", n_in, width, "embed", out))
        rows = chain(*steps)
        if self.multipatch:  # the sizes hold the largest patch
            rows += (tuple(self._embedding(size, width, tokens) for size in (8, 16)),)
        if self.coprime_patches:
            widths = [int(part) for part in self.coprime_patches.split(",")]
            branch_d = width // 2
            branch_nodes = []
            for extra in widths:
                c_in = 2 * extra
                c_params = c_in * width + width + width * branch_d + branch_d + c_in * branch_d + branch_d
                branch_nodes.append(
                    Node(
                        f"coprime_{extra}",
                        f"Coprime branch P = {extra}",
                        "embed",
                        f"B × {tokens} × {branch_d}",
                        params=c_params,
                        sub=f"{c_in} → {width} → {branch_d} (residual MLP)",
                        detached=True,
                    )
                )
            fuse_in = width + len(widths) * branch_d
            fuse_params = fuse_in * width + width + width * width + width + fuse_in * width + width
            fuse_node = Node(
                "coprime_fuse",
                "Multi-frequency fusion MLP",
                "embed",
                out,
                params=fuse_params,
                sub=f"{fuse_in} → {width} → {width} (+ residual)",
                detached=True,
            )
            rows += (tuple(branch_nodes), (fuse_node,))
        graph = Graph(rows, flow.dims(sizes), out, skips)
        sub = f"{tokens} patches × {patch} steps → {width}" + (f", residual MLP {self.hidden}" if self.hidden else "")
        if self.multipatch:
            sub += ", one per patch size 8, 16, 32"
        if self.coprime_patches:
            sub += f", + coprime ({self.coprime_patches})"
        return group(key, self.label, self.kind, graph, sub, self.doc), Flow(tokens, 0, flow.scaled)


@dataclass(frozen=True)
class FutureTokens:
    type_name: ClassVar[str] = "future_tokens"
    label: ClassVar[str] = "Future tokens"
    kind: ClassVar[Kind] = "embed"
    doc: ClassVar[str] = "Appends ⌈H / P⌉ learned future tokens."

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        return []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        count, width = math.ceil(sizes.max_horizon / sizes.patch_length), sizes.d_model
        merged = Flow(flow.tokens, count, flow.scaled)
        sources = (
            operation("context", "Context tokens", flow.dims(sizes)),
            Node(
                "token",
                "Learned token",
                "embed",
                f"1 × {width}",
                params=width,
                sub=f"one vector, used {count} times",
                detached=True,
            ),
        )
        concat = operation("concat", "Concat", merged.dims(sizes), sub=f"{flow.tokens} context + {count} future")
        graph = Graph((sources, (concat,)), flow.dims(sizes), merged.dims(sizes))
        sub = f"+{count} learned tokens for H = {sizes.max_horizon}"
        return group(key, self.label, self.kind, graph, sub, self.doc), merged


@dataclass(frozen=True)
class Position:
    type_name: ClassVar[str] = "position"
    label: ClassVar[str] = "Position"
    kind: ClassVar[Kind] = "embed"
    doc: ClassVar[str] = "Adds a positional encoding to each token."
    method: Literal["learned", "sinusoidal"] = choice_field("Table", "learned", ("learned", "sinusoidal"))

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        return []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        count, width, dims = flow.length, sizes.d_model, flow.dims(sizes)
        if self.method == "learned":
            table = Node(
                "table",
                "Position table",
                "embed",
                f"{count} × {width}",
                params=count * width,
                sub=f"{count} learned vectors",
                detached=True,
            )
            sub = f"learned, {count} positions"
        else:
            table = Node("table", "Sinusoidal table", "op", f"{count} × {width}", sub="fixed sin, cos", detached=True)
            sub = "sinusoidal, no parameters"
        rows = ((operation("tokens", "Tokens", dims), table), (operation("add", "Add", dims, symbol="+"),))
        return group(key, self.label, self.kind, Graph(rows, dims, dims), sub, self.doc), flow


@dataclass(frozen=True)
class Transformer:
    type_name: ClassVar[str] = "transformer"
    label: ClassVar[str] = "Transformer"
    kind: ClassVar[Kind] = "attention"
    doc: ClassVar[str] = "Stack of self-attention + FFN layers."
    layers: int = int_field("Layers", 4, 1, 64)
    heads: int = int_field("Heads", 8, 1, 64, "The model width must be a multiple of the heads.")
    d_ff: int = int_field("Feed-forward width", 1024, 8, 16384)
    ffn: Literal["gelu", "swiglu"] = choice_field(
        "Feed-forward", "gelu", ("gelu", "swiglu"), "gelu: 2 Linear layers with bias. swiglu: 3 without bias."
    )
    causal: bool = bool_field("Causal", False, "Each token attends only to itself and to earlier tokens.")
    norm: Literal["pre", "post"] = choice_field(
        "Norm position", "pre", ("pre", "post"), "Before or after each sublayer."
    )
    norm_type: Literal["layernorm", "rmsnorm"] = choice_field(
        "Norm", "layernorm", ("layernorm", "rmsnorm"), "layernorm: scale and shift. rmsnorm: scale only."
    )
    rope: bool = bool_field("RoPE", False, "Rotary position embeddings on Q and K.")

    def _norm(self, key: str, width: int, dims: str, label: str = "") -> Node:
        make = rms_norm if self.norm_type == "rmsnorm" else layer_norm
        name = "RMSNorm" if self.norm_type == "rmsnorm" else "LayerNorm"
        return make(key, width, dims, f"{label} {name}".strip())

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        if sizes.d_model % self.heads:
            return [f"the model width {sizes.d_model} is not a multiple of {self.heads} heads."]
        return []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        width, dims = sizes.d_model, flow.dims(sizes)
        rows: list[tuple[Node, ...]] = [(self._layer(width, flow.length, dims),)]
        if self.norm == "pre":
            rows.append((self._norm("final", width, dims, "Final"),))
        sub = f"{self.layers} layers · {self.heads} heads · {self.ffn} {self.d_ff}" + (
            " · causal" if self.causal else ""
        )
        return group(key, self.label, self.kind, Graph(tuple(rows), dims, dims), sub, self.doc), flow

    def _attention(self, width: int, count: int, dims: str) -> Node:
        head_width = width // self.heads
        split = f"B × {self.heads} × {count} × {head_width}"
        product = "softmax(QKᵀ / √d) V" + (", causal mask" if self.causal else "")
        rotate = (operation("rope", "Rotate Q and K", dims, sub="by token position (RoPE)"),)
        rows = (
            tuple(linear(name.lower(), f"Linear {name}", width, width, "attention", dims) for name in ("Q", "K", "V")),
            *((rotate,) if self.rope else ()),
            (operation("split", "Split heads", split, sub=f"{self.heads} heads of {head_width}"),),
            (operation("scores", "Scaled dot-product", split, sub=product),),
            (operation("merge", "Concat heads", dims),),
            (linear("out", "Linear out", width, width, "attention", dims),),
        )
        doc = "Multi-head QKᵀ attention over tokens."
        sub = f"{self.heads} heads of {head_width}" + (", causal" if self.causal else "")
        return group("attn", "Multi-head attention", "attention", Graph(rows, dims, dims), sub, doc)

    def _feed_forward(self, width: int, count: int, dims: str) -> Node:
        inner = f"B × {count} × {self.d_ff}"
        if self.ffn == "gelu":
            rows = chain(
                linear("up", "Linear up", width, self.d_ff, "mlp", inner),
                operation("act", "GELU", inner),
                linear("down", "Linear down", self.d_ff, width, "mlp", dims),
            )
        else:
            rows = (
                (
                    linear("gate", "Linear gate", width, self.d_ff, "mlp", inner, bias=False),
                    linear("up", "Linear up", width, self.d_ff, "mlp", inner, bias=False),
                ),
                (operation("glu", "SiLU(gate) ⊙ up", inner),),
                (linear("down", "Linear down", self.d_ff, width, "mlp", dims, bias=False),),
            )
        doc = "Per-token feed-forward MLP."
        sub = f"{width} → {self.d_ff} → {width}, {self.ffn}"
        return group("ffn", "Feed-forward", "mlp", Graph(rows, dims, dims), sub, doc)

    def _layer(self, width: int, count: int, dims: str) -> Node:
        attention, feed_forward = self._attention(width, count, dims), self._feed_forward(width, count, dims)
        first, second = operation("add1", "Add", dims, symbol="+"), operation("add2", "Add", dims, symbol="+")
        if self.norm == "pre":
            rows = chain(
                self._norm("ln1", width, dims), attention, first, self._norm("ln2", width, dims), feed_forward, second
            )
            skips = (Skip("ln1", "add1"), Skip("ln2", "add2"))
        else:
            rows = chain(
                attention, first, self._norm("ln1", width, dims), feed_forward, second, self._norm("ln2", width, dims)
            )
            skips = (Skip("attn", "add1"), Skip("ffn", "add2"))
        doc = "Attention + FFN with residual and norm."
        sub = f"{self.norm}-norm, {self.layers} copies"
        return group("layer", "Transformer layer", "attention", Graph(rows, dims, dims, skips), sub, doc, self.layers)


@dataclass(frozen=True)
class ResidualMLP:
    type_name: ClassVar[str] = "residual_mlp"
    label: ClassVar[str] = "Residual MLP"
    kind: ClassVar[Kind] = "mlp"
    doc: ClassVar[str] = "Per-token residual MLP."
    hidden: int = int_field("Hidden width", 1024, 8, 16384)

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        return []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        width, dims = sizes.d_model, flow.dims(sizes)
        inner = f"B × {flow.length} × {self.hidden}"
        rows = chain(
            layer_norm("ln", width, dims),
            linear("up", "Linear up", width, self.hidden, "mlp", inner),
            operation("act", "GELU", inner),
            linear("down", "Linear down", self.hidden, width, "mlp", dims),
            operation("add", "Add", dims, symbol="+"),
        )
        graph = Graph(rows, dims, dims, (Skip("ln", "add"),))
        return group(key, self.label, self.kind, graph, f"{width} → {self.hidden} → {width}", self.doc), flow


@dataclass(frozen=True)
class QuantileHead:
    type_name: ClassVar[str] = "quantile_head"
    label: ClassVar[str] = "Quantile head"
    kind: ClassVar[Kind] = "output"
    doc: ClassVar[str] = f"Maps each token to steps × {N_QUANTILES} quantiles."
    output_patch: int = int_field(
        "Output patch", 32, 1, 1024, "Steps that one token forecasts. With future tokens, use the patch length."
    )

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        if flow.future_tokens and self.output_patch != sizes.patch_length:
            return [
                f"with future tokens, the output patch ({self.output_patch}) must equal "
                f"the patch length ({sizes.patch_length})."
            ]
        return []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        width, steps_per_token = sizes.d_model, self.output_patch
        n_out = steps_per_token * N_QUANTILES
        if flow.future_tokens:
            count = flow.future_tokens
            dims = f"B × {sizes.max_horizon} × {N_QUANTILES}"
            steps = [
                operation("select", "Take future tokens", f"B × {count} × {width}", sub=f"the last {count} tokens"),
                linear("proj", "Linear", width, n_out, "output", f"B × {count} × {n_out}"),
                operation(
                    "reshape",
                    "Reshape",
                    f"B × {count * steps_per_token} × {N_QUANTILES}",
                    sub=f"{count} tokens × {steps_per_token} steps",
                ),
                operation("crop", "Crop to the horizon", dims, sub=f"keep the first H ≤ {sizes.max_horizon} steps"),
            ]
            sub = f"{count} tokens × {steps_per_token} steps × {N_QUANTILES} quantiles"
        else:
            count = flow.tokens
            dims = f"B × {count} × {steps_per_token} × {N_QUANTILES}"
            steps = [
                linear("proj", "Linear", width, n_out, "output", f"B × {count} × {n_out}"),
                operation("reshape", "Reshape", dims, sub=f"token i forecasts the {steps_per_token} steps after it"),
            ]
            sub = f"each token → next {steps_per_token} steps × {N_QUANTILES} quantiles"
        if flow.scaled:
            steps.append(operation("unscale", "Undo the scaling", dims, symbol="×"))
        graph = Graph(chain(*steps), flow.dims(sizes), dims)
        return group(key, self.label, self.kind, graph, sub, self.doc), flow


@dataclass(frozen=True)
class BinEmbed:
    type_name: ClassVar[str] = "bin_embed"
    label: ClassVar[str] = "Bin embedding"
    kind: ClassVar[Kind] = "embed"
    doc: ClassVar[str] = "Quantizes steps into B bins and embeds each patch."
    bins: int = int_field("Bins", 512, 2, 65536, "Bins over the scaled range; one more id marks a missing step.")
    bin_range: int = int_field("Bin range", 10, 1, 1000, "The bins cover [-range, range] in scaled units.")
    bin_dim: int = int_field("Bin vector", 32, 1, 4096, "Numbers in the vector of one bin.")

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        return []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        patch, width, tokens = sizes.patch_length, sizes.d_model, sizes.tokens
        steps = tokens * patch
        concat = patch * self.bin_dim
        rows = chain(
            operation("bucketize", "Clip and bucketize", f"B × {steps}", sub=f"{self.bins} bins on ±{self.bin_range}"),
            Node(
                "table",
                "Bin vectors",
                "embed",
                f"B × {steps} × {self.bin_dim}",
                params=(self.bins + 1) * self.bin_dim,
                sub=f"{self.bins + 1} ids × {self.bin_dim}",
            ),
            operation("concat", "Concat each patch", f"B × {tokens} × {concat}", sub=f"{patch} steps × {self.bin_dim}"),
            linear("proj", "Linear", concat, width, "embed", f"B × {tokens} × {width}"),
        )
        graph = Graph(rows, flow.dims(sizes), f"B × {tokens} × {width}")
        sub = f"{self.bins} bins, {tokens} patches × {patch} steps → {width}"
        return group(key, self.label, self.kind, graph, sub, self.doc), Flow(tokens, 0, flow.scaled)


@dataclass(frozen=True)
class StepHead:
    type_name: ClassVar[str] = "step_head"
    label: ClassVar[str] = "Per-step head"
    kind: ClassVar[Kind] = "output"
    doc: ClassVar[str] = "Projects each token to per-step predictions."
    output: Literal["quantile", "point", "bins"] = choice_field(
        "Output",
        "quantile",
        ("quantile", "point", "bins"),
        "quantile: pinball loss. point: MSE or Huber. bins: cross-entropy.",
    )
    step_dim: int = int_field("Step vector", 64, 1, 4096, "Numbers per future step before the last Linear layer.")
    bins: int = int_field("Bins", 512, 2, 65536, "Classes of the bins output.")
    steps_per_token: int = int_field(
        "Steps per token", 0, 0, 4096, "0: the patch length. A decoder token can forecast more, as in TimesFM."
    )
    multipatch: bool = bool_field("Patch per step length", False, "One Linear per patch size: 8, 16 or 32.")

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        return []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        width, patch = sizes.d_model, self.steps_per_token or sizes.patch_length
        count = flow.future_tokens or flow.tokens
        steps = count * patch
        n_out = {"quantile": N_QUANTILES, "point": 1, "bins": self.bins}[self.output]
        last = {
            "quantile": operation("sort", "Sort the quantiles", f"B × {steps} × {N_QUANTILES}"),
            "point": operation("repeat", "Use it for every quantile", f"B × {steps} × {N_QUANTILES}"),
            "bins": operation("cdf", "Quantiles from the bins", f"B × {steps} × {N_QUANTILES}", sub="softmax, CDF"),
        }[self.output]
        nodes = [
            operation("select", "Take future tokens", f"B × {count} × {width}", sub=f"the last {count} tokens")
            if flow.future_tokens
            else operation(
                "select", "Take every token", f"B × {count} × {width}", sub=f"each forecasts the next {patch} steps"
            ),
            linear(
                "expand",
                "Linear to steps",
                width,
                patch * self.step_dim,
                "output",
                f"B × {count} × {patch * self.step_dim}",
            ),
            operation("reshape", "Reshape", f"B × {steps} × {self.step_dim}", sub=f"{patch} steps per token"),
            operation("act", "GELU", f"B × {steps} × {self.step_dim}"),
            linear("read", f"Linear to {self.output}", self.step_dim, n_out, "output", f"B × {steps} × {n_out}"),
            last,
        ]
        dims = f"B × {steps} × {N_QUANTILES}"
        if flow.scaled:
            nodes.append(operation("unscale", "Undo the scaling", dims, symbol="×"))
        sub = f"{patch} steps × {self.output} per token"
        rows = chain(*nodes)
        if self.multipatch:  # the sizes hold the largest patch
            rows += (
                tuple(
                    Node(
                        f"expand{size}",
                        f"Linear to steps, P = {size}",
                        "output",
                        f"B × {count} × {size * self.step_dim}",
                        params=(width + 1) * size * self.step_dim,
                        detached=True,
                    )
                    for size in (8, 16)
                ),
            )
        return group(key, self.label, self.kind, Graph(rows, flow.dims(sizes), dims), sub, self.doc), flow


@dataclass(frozen=True)
class FreqEmbed:
    type_name: ClassVar[str] = "freq_embed"
    label: ClassVar[str] = "Frequency embedding"
    kind: ClassVar[Kind] = "embed"
    doc: ClassVar[str] = "Adds MLP(log seconds per step) to each token."
    hidden: int = int_field("Hidden width", 32, 1, 1024)
    dropout: int = int_field("Dropout %", 20, 0, 100, "Share of training windows that get the unknown token.")

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        return []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        width, dims = sizes.d_model, flow.dims(sizes)
        unknown = Node(
            "unknown", "Unknown token", "embed", f"1 × {width}", params=width, sub="one vector", detached=True
        )
        rows = (
            (operation("rate", "log(seconds per step)", "B × 1", sub="NaN when unknown"),),
            (linear("hidden", "Linear in", 1, self.hidden, "embed", f"B × {self.hidden}"),),
            (operation("act", "GELU", f"B × {self.hidden}"),),
            (linear("out", "Linear out", self.hidden, width, "embed", f"B × {width}"), unknown),
            (operation("pick", "Pick", f"B × {width}", sub=f"unknown if missing or dropped ({self.dropout} %)"),),
            (operation("add", "Add to every token", dims, symbol="+"),),
        )
        return group(key, self.label, self.kind, Graph(rows, dims, dims), "log seconds per step", self.doc), flow


@dataclass(frozen=True)
class CalendarEmbed:
    type_name: ClassVar[str] = "calendar_embed"
    label: ClassVar[str] = "Calendar embedding"
    kind: ClassVar[Kind] = "embed"
    doc: ClassVar[str] = "Adds sin/cos calendar features per patch."
    dropout: int = int_field("Dropout %", 25, 0, 100, "Share of training windows that lose their calendar.")

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        return []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        width, dims, count = sizes.d_model, flow.dims(sizes), flow.length
        rows = chain(
            operation("features", "Calendar features", f"B × {count} × 11", sub="5 cycles × sin, cos, valid bit"),
            linear("proj", "Linear", 11, width, "embed", f"B × {count} × {width}"),
            operation("add", "Add to each token", dims, symbol="+"),
        )
        return group(key, self.label, self.kind, Graph(rows, dims, dims), "5 cycles, masked", self.doc), flow


@dataclass(frozen=True)
class FlattenHead:
    type_name: ClassVar[str] = "flatten_head"
    label: ClassVar[str] = "Flatten head"
    kind: ClassVar[Kind] = "output"
    doc: ClassVar[str] = "Flattens context tokens and projects to horizon."
    output: Literal["quantile", "point", "bins"] = choice_field("Output", "quantile", ("quantile", "point", "bins"))
    flatten_dim: int = int_field("Token width", 8, 1, 1024, "Numbers kept per token before the flatten.")
    step_dim: int = int_field("Step vector", 8, 1, 4096)
    bins: int = int_field("Bins", 512, 2, 65536)

    def problems(self, sizes: Sizes, flow: Flow) -> list[str]:
        return ["a flatten head reads the context tokens; remove the future tokens."] if flow.future_tokens else []

    def node(self, key: str, sizes: Sizes, flow: Flow) -> tuple[Node, Flow]:
        width, count, horizon = sizes.d_model, flow.tokens, sizes.max_horizon
        flat = count * self.flatten_dim
        n_out = {"quantile": N_QUANTILES, "point": 1, "bins": self.bins}[self.output]
        dims = f"B × {horizon} × {N_QUANTILES}"
        nodes = [
            linear(
                "narrow", "Linear per token", width, self.flatten_dim, "output", f"B × {count} × {self.flatten_dim}"
            ),
            operation("flatten", "Flatten", f"B × {flat}"),
            linear(
                "expand", "Linear to steps", flat, horizon * self.step_dim, "output", f"B × {horizon * self.step_dim}"
            ),
            operation("reshape", "Reshape", f"B × {horizon} × {self.step_dim}"),
            operation("act", "GELU", f"B × {horizon} × {self.step_dim}"),
            linear("read", f"Linear to {self.output}", self.step_dim, n_out, "output", f"B × {horizon} × {n_out}"),
            operation("quantiles", "Quantiles", dims),
        ]
        if flow.scaled:
            nodes.append(operation("unscale", "Undo the scaling", dims, symbol="×"))
        sub = f"{count} tokens × {self.flatten_dim} → {horizon} steps"
        return group(key, self.label, self.kind, Graph(chain(*nodes), flow.dims(sizes), dims), sub, self.doc), flow


TOKENIZERS = frozenset({"patch_embed", "bin_embed"})
HEADS = frozenset({"quantile_head", "step_head", "flatten_head"})

BLOCK_TYPES: dict[str, type[Block]] = {
    block.type_name: block
    for block in (
        Scaler,
        PatchEmbed,
        BinEmbed,
        FutureTokens,
        FreqEmbed,
        CalendarEmbed,
        Position,
        Transformer,
        ResidualMLP,
        QuantileHead,
        StepHead,
        FlattenHead,
    )
}


@dataclass(frozen=True)
class Description:
    errors: tuple[str, ...]
    parameters: int
    breakdown: dict[str, int]  # parameters per kind, in KINDS order
    tokens: int
    future_tokens: int
    graph: Graph | None


def check_value(spec: FieldSpec, default: Value, value: object) -> str | None:
    if isinstance(default, bool):
        return None if isinstance(value, bool) else "must be true or false"
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            return "must be a whole number"
        too_small = spec.minimum is not None and value < spec.minimum
        too_large = spec.maximum is not None and value > spec.maximum
        return f"must be between {spec.minimum} and {spec.maximum}" if too_small or too_large else None
    return None if value in spec.choices else f"must be one of {', '.join(spec.choices)}"


def parse_fields[T](
    cls: type[T], raw: Mapping[str, object], where: str, errors: list[str], ignore: frozenset[str] = frozenset()
) -> T:
    """Build `cls` from the fields present in `raw` (defaults for the others); append each problem to `errors`."""
    values: dict[str, object] = {}
    for item in fields(cls):
        if item.name in raw:
            problem = check_value(item.metadata["spec"], item.default, raw[item.name])
            if problem:
                errors.append(f"{where}{item.name} {problem}.")
            else:
                values[item.name] = raw[item.name]
    unknown = sorted(set(raw) - {item.name for item in fields(cls)} - ignore)
    if unknown:
        errors.append(f"{where}unknown field {', '.join(unknown)}.")
    return cls(**values)


def parse_block(raw: object, number: int, errors: list[str]) -> Block | None:
    if not isinstance(raw, Mapping):
        errors.append(f"Block {number} is not an object.")
        return None
    block_type = BLOCK_TYPES.get(str(raw.get("type")))
    if block_type is None:
        errors.append(f"Block {number} has an unknown type {raw.get('type')!r}.")
        return None
    return parse_fields(block_type, raw, f"Block {number} ({block_type.label}): ", errors, frozenset({"type"}))


def order_problems(blocks: list[Block]) -> list[str]:
    names = [block.type_name for block in blocks]
    tokenizers = [index for index, name in enumerate(names) if name in TOKENIZERS]
    heads = [index for index, name in enumerate(names) if name in HEADS]
    problems = []
    if len(tokenizers) != 1:
        problems.append("Use exactly one tokenizer: a patch embedding or a bin embedding.")
    if len(heads) != 1:
        problems.append("Use exactly one head: a quantile head, a per-step head or a flatten head.")
    for name in ("scaler", "future_tokens"):
        if names.count(name) > 1:
            problems.append(f"Use at most one {BLOCK_TYPES[name].label.lower()} block.")
    if heads and heads[-1] != len(names) - 1:
        problems.append("Put the head last.")
    if tokenizers:
        first = tokenizers[0]
        if "scaler" in names[first:]:
            problems.append("Put the scaler before the tokenizer: it scales the raw series.")
        early = [name for name in names[:first] if name != "scaler"]
        if early:
            problems.append(f"Put the {BLOCK_TYPES[early[0]].label.lower()} after the tokenizer: it needs tokens.")
    rotary = any(getattr(block, "rope", False) for block in blocks)
    if "future_tokens" in names and not rotary and "position" not in names[names.index("future_tokens") :]:
        problems.append("Put a position block after the future tokens: without it, every future token is the same.")
    return problems


def kind_totals(node: Node, copies: int = 1) -> Counter[str]:
    copies *= node.repeat
    if node.graph is None:
        return Counter({node.kind: node.params * copies})
    totals: Counter[str] = Counter()
    for row in node.graph.rows:
        for child in row:
            totals.update(kind_totals(child, copies))
    for skip in node.graph.skips:
        totals[skip.kind] += skip.params * copies
    return totals


def describe(config: Mapping[str, object]) -> Description:
    errors: list[str] = []
    sizes = parse_fields(Sizes, config, "", errors, META_KEYS)
    raw_blocks = config.get("blocks")
    blocks: list[Block] = []
    if isinstance(raw_blocks, list) and raw_blocks:
        for number, raw in enumerate(raw_blocks, start=1):
            block = parse_block(raw, number, errors)
            if block is not None:
                blocks.append(block)
    else:
        errors.append("blocks must be a non-empty list.")
    if errors:
        return Description(tuple(errors), 0, {}, 0, 0, None)

    errors += order_problems(blocks)
    flow, nodes = Flow(), []
    for index, block in enumerate(blocks):
        errors += [f"Block {index + 1} ({block.label}): {problem}" for problem in block.problems(sizes, flow)]
        node, flow = block.node(f"b{index}", sizes, flow)
        nodes.append(node)
    model = group("model", "Model", "op", Graph(chain(*nodes), f"B × {sizes.context_length}", nodes[-1].dims))
    totals = kind_totals(model)
    breakdown = {kind: totals[kind] for kind in KINDS if totals[kind]}
    return Description(tuple(errors), model.params, breakdown, flow.tokens, flow.future_tokens, model.graph)


def field_schema(item: Field[object]) -> dict[str, object]:
    spec: FieldSpec = item.metadata["spec"]
    default = item.default
    kind = "bool" if isinstance(default, bool) else "int" if isinstance(default, int) else "choice"
    return {
        "name": item.name,
        "label": spec.label,
        "kind": kind,
        "default": default,
        "min": spec.minimum,
        "max": spec.maximum,
        "choices": list(spec.choices),
        "hint": spec.hint,
    }


def schema() -> dict[str, object]:
    """The editable fields of the sizes and of each block type, for the model lab editor."""
    return {
        "sizes": [field_schema(item) for item in fields(Sizes)],
        "blocks": [
            {
                "type": block.type_name,
                "label": block.label,
                "kind": block.kind,
                "doc": block.doc,
                "fields": [field_schema(item) for item in fields(block)],
            }
            for block in BLOCK_TYPES.values()
        ],
    }
