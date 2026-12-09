"""One shape for everything `check` and `probe` report, so a finding always keeps what was
observed apart from what it probably means.

Tim Urista's review of the gpu-fit 2 announcement asked for exactly this: label each finding
with its layer, and "distinguish an observed failure from a likely diagnosis and point to the
evidence for each", so a symptom (a slow reply, a smaller cache) never reads as proof of its
cause. The nine layers are the map in /2026/11/self-hosted-ai-layer-by-layer/.
"""

from dataclasses import asdict, dataclass

LAYER_NAMES = {
    1: "Memory budget",
    2: "Weight precision",
    3: "KV cache",
    4: "GPU count",
    5: "Request slots",
    6: "Shared GPU",
    7: "Concurrency",
    8: "Health",
    9: "Output trust",
}


@dataclass
class Finding:
    layer: int           # 1-9, the layer the finding belongs to
    observed: str        # what was actually read from the server/measurement
    expected: str        # what the plan (or baseline) predicted
    diagnosis: str       # what the gap most likely means — held apart from `observed`
    evidence: str        # where `observed` came from (endpoint, metric name, raw value)
    ok: bool             # True when observed matches expected within tolerance
    confidence: str = "measured"  # measured | calculated | unknown
    informational: bool = False   # a snapshot/context note, not a pass/fail comparison

    @property
    def layer_name(self) -> str:
        return LAYER_NAMES.get(self.layer, "?")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["layer_name"] = self.layer_name
        return d


def render_text(findings: list, header: str) -> str:
    """A human-readable report: one block per finding, observed and diagnosis kept separate.

    The diagnosis is shown whenever the finding is not a clean measured pass — a failure, an
    unread layer, or a value only calculated from the plan — so a caveat is never hidden."""
    lines = ["", header, ""]
    for f in findings:
        mark = "✓" if f.ok else ("·" if f.confidence == "unknown" else "✗")
        lines.append(f"  {mark} Layer {f.layer} · {f.layer_name}")
        lines.append(f"      observed:  {f.observed}")
        lines.append(f"      expected:  {f.expected}")
        if not f.ok or f.confidence != "measured":
            lines.append(f"      diagnosis: {f.diagnosis}")
        lines.append(f"      evidence:  {f.evidence}  [{f.confidence}]")
        lines.append("")
    return "\n".join(lines)
