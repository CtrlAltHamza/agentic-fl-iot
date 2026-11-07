"""Structured contracts shared by baseline and agentic controllers."""
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional


@dataclass
class ClientState:
    cid: int
    bandwidth_mbps: float      # uplink bandwidth
    battery: float             # 0..1 remaining charge
    compute_speed: float       # relative speed (1.0 = reference device)
    dropout_prob: float        # chance the device fails in a round
    n_samples: int
    initial_battery: float = 1.0
    total_participations: int = 0
    last_selected_round: int = -1
    historical_dropouts: int = 0
    class_counts: Dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Decision:
    """What a controller decides each round."""
    selected: List[int]
    local_epochs: int = 1
    client_epochs: Dict[int, int] = field(default_factory=dict)  # per-client adaptive epochs
    compress: bool = False                                      # update compression
    reasoning: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    reflection_count: int = 0

    def get_epochs(self, cid: int) -> int:
        return self.client_epochs.get(cid, self.local_epochs)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryStep:
    thought: str
    tool: str
    tool_input: Dict[str, Any]
    tool_output: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryRecord:
    round: int
    thoughts: List[str] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    proposed_decision: Optional[Dict[str, Any]] = None
    guardrail_checks: List[Dict[str, Any]] = field(default_factory=list)
    reflections: List[str] = field(default_factory=list)
    final_decision: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RoundRecord:
    round: int
    accuracy: float
    loss: float
    comm_mb: float
    energy_j: float
    round_time_s: float
    n_selected: int
    n_dropped: int
    selected: List[int] = field(default_factory=list)
    client_epochs: Dict[int, int] = field(default_factory=dict)
    fairness_index: float = 1.0
    trajectory: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
