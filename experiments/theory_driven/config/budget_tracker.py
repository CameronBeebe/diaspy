"""Unified budget tracking for experiments.

UnifiedBudget reads actual LM histories for call counts and provider costs.
GEPA can overshoot by one iteration. Legacy manual accounting remains only for
pilot optimizers outside the stage-0 GEPA path.
"""

from typing import List, Optional, Dict, Any
import threading


class UnifiedBudget:
    """GEPA stopper and live accounting over unique LM histories.

    Use fresh LMs per run. Aliased roles are attributed to the first role in
    insertion order, since a shared LM history cannot distinguish its callers.
    Unlabelled positional LMs receive ``lm_N`` roles. No history is reset here.
    """

    def __init__(
        self, units: int, max_usd: float, *lms: Any,
        roles: Optional[Dict[str, Any]] = None,
    ):
        self.max_units = units
        self.max_usd = max_usd
        self.stop_triggered = False
        self.stop_calls: int | None = None
        self.lms: List[Any] = []
        self.roles: Dict[str, Any] = {}
        # Manual accounting for calls that do not flow through an LM history
        # (e.g. Jev/TypeSafe credence calls). Task/reflection rollouts are
        # counted from LM histories, so record_task_call/record_reflection_call
        # only append to the log to avoid double counting.
        self._jev_calls = 0
        self._jev_cost = 0.0
        self._call_log: List[Dict[str, Any]] = []
        seen: set[int] = set()
        for role, lm in (roles or {}).items():
            if id(lm) not in seen:
                seen.add(id(lm))
                self.lms.append(lm)
                self.roles[role] = lm
        for lm in lms:
            if id(lm) not in seen:
                seen.add(id(lm))
                self.lms.append(lm)
                self.roles[f"lm_{len(self.lms)}"] = lm

    def used_calls(self) -> int:
        return sum(len(lm.history) for lm in self.lms) + self._jev_calls

    def used_usd(self) -> float:
        return (sum(float(entry.get("cost") or 0) for lm in self.lms for entry in lm.history)
                + self._jev_cost)

    def record_task_call(self, input_tokens: int = 0, output_tokens: int = 0,
                         provider_cost: Optional[float] = None,
                         cost: Optional[float] = None,
                         metadata: Optional[Dict[str, Any]] = None) -> None:
        """Log a task LM call. Units are counted from the LM history, not here."""
        self._call_log.append({
            "type": "task_lm",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost if cost is not None else provider_cost,
            "metadata": metadata or {},
        })

    def record_reflection_call(self, input_tokens: int = 0, output_tokens: int = 0,
                               provider_cost: Optional[float] = None,
                               cost: Optional[float] = None,
                               metadata: Optional[Dict[str, Any]] = None) -> None:
        """Log a reflection/critic LM call. Units are counted from LM histories."""
        self._call_log.append({
            "type": "reflection_lm",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost if cost is not None else provider_cost,
            "metadata": metadata or {},
        })

    def record_jev_call(self, input_tokens: int = 0, output_tokens: int = 0,
                        cost: float = 0.0,
                        metadata: Optional[Dict[str, Any]] = None) -> None:
        """Record a Jev (TypeSafe) call. Jev calls have no LM history, so they
        are counted here toward both units and dollars."""
        self._jev_calls += 1
        self._jev_cost += cost
        self._call_log.append({
            "type": "jev",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
            "metadata": metadata or {},
        })

    def get_call_log(self) -> List[Dict[str, Any]]:
        return list(self._call_log)

    @property
    def total_units(self) -> int:
        return self.used_calls()

    @property
    def total_cost(self) -> float:
        return self.used_usd()

    @property
    def budget_exhausted(self) -> bool:
        return self.used_calls() >= self.max_units or self.used_usd() >= self.max_usd

    def __call__(self, gepa_state: Any) -> bool:
        exhausted = self.budget_exhausted
        if exhausted and not self.stop_triggered:
            self.stop_triggered = True
            self.stop_calls = self.used_calls()
        return exhausted

    def get_stats(self) -> Dict[str, Any]:
        role_calls = {role: len(lm.history) for role, lm in self.roles.items()}
        role_costs = {
            role: sum(float(entry.get("cost") or 0) for entry in lm.history)
            for role, lm in self.roles.items()
        }
        if self._jev_calls > 0 or self._jev_cost > 0.0:
            role_calls["jev"] = self._jev_calls
            role_costs["jev"] = self._jev_cost
        return {
            "max_units": self.max_units,
            "max_usd": self.max_usd,
            "stop_triggered": self.stop_triggered,
            "stop_calls": self.stop_calls,
            "total_units": self.used_calls(),
            "total_cost": self.used_usd(),
            "role_calls": role_calls,
            "overshoot_units": max(0, self.used_calls() - self.max_units),
            "overshoot_usd": max(0.0, self.used_usd() - self.max_usd),
            "role_costs": role_costs,
            "task_lm_calls": role_calls.get("task", 0),
            "reflection_lm_calls": role_calls.get("reflection", 0),
            "critic_lm_calls": role_calls.get("critic", 0),
            "jev_calls": self._jev_calls,
            "jev_cost": self._jev_cost,
            "budget_exhausted": self.budget_exhausted,
        }


class BudgetTracker:
    """Thread-safe budget tracker for unified call accounting."""
    
    def __init__(
        self,
        max_units: int,
        cost_per_million_input: float = 0.117,
        cost_per_million_output: float = 0.455,
    ):
        """Initialize budget tracker.
        
        Args:
            max_units: Maximum number of units (calls) allowed
            cost_per_million_input: Cost per million input tokens
            cost_per_million_output: Cost per million output tokens
        """
        self.max_units = max_units
        self.cost_per_million_input = cost_per_million_input
        self.cost_per_million_output = cost_per_million_output
        
        self._lock = threading.RLock()  # RLock to allow re-entrant access
        self._task_lm_calls = 0
        self._reflection_lm_calls = 0
        self._jev_calls = 0
        
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cost = 0.0
        
        self._call_log: List[Dict[str, Any]] = []
    
    def record_task_call(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        provider_cost: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Record a task LM call.
        
        Args:
            input_tokens: Input tokens (for fallback calculation)
            output_tokens: Output tokens (for fallback calculation)
            provider_cost: Provider-reported cost (preferred if available)
            metadata: Additional metadata
        """
        with self._lock:
            self._task_lm_calls += 1
            self._total_input_tokens += input_tokens
            self._total_output_tokens += output_tokens
            
            # Prefer provider-reported cost (e.g., from OpenRouter)
            if provider_cost is not None:
                cost = provider_cost
            else:
                # Fallback: estimate from tokens
                cost = (
                    input_tokens * self.cost_per_million_input / 1_000_000 +
                    output_tokens * self.cost_per_million_output / 1_000_000
                )
            
            self._total_cost += cost
            self._call_log.append({
                "type": "task_lm",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost": cost,
                "provider_cost": provider_cost is not None,
                "metadata": metadata or {},
            })
    
    def record_reflection_call(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        provider_cost: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Record a reflection/critic LM call.
        
        Args:
            input_tokens: Input tokens (for fallback calculation)
            output_tokens: Output tokens (for fallback calculation)
            provider_cost: Provider-reported cost (preferred if available)
            metadata: Additional metadata
        """
        with self._lock:
            self._reflection_lm_calls += 1
            self._total_input_tokens += input_tokens
            self._total_output_tokens += output_tokens
            
            # Prefer provider-reported cost
            if provider_cost is not None:
                cost = provider_cost
            else:
                # Fallback: estimate from tokens
                cost = (
                    input_tokens * self.cost_per_million_input / 1_000_000 +
                    output_tokens * self.cost_per_million_output / 1_000_000
                )
            
            self._total_cost += cost
            self._call_log.append({
                "type": "reflection_lm",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost": cost,
                "provider_cost": provider_cost is not None,
                "metadata": metadata or {},
            })
    
    def record_jev_call(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Record a Jev (TypeSafe) call.
        
        Jev has different pricing: $0.042 per million input, output free.
        """
        with self._lock:
            self._jev_calls += 1
            self._total_input_tokens += input_tokens
            self._total_output_tokens += output_tokens
            self._total_cost += cost
            self._call_log.append({
                "type": "jev",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost": cost,
                "metadata": metadata or {},
            })
    
    @property
    def total_units(self) -> int:
        """Total units used (task calls + reflection calls + jev calls)."""
        with self._lock:
            return self._task_lm_calls + self._reflection_lm_calls + self._jev_calls
    
    @property
    def total_cost(self) -> float:
        """Total cost in dollars."""
        with self._lock:
            return self._total_cost
    
    @property
    def budget_exhausted(self) -> bool:
        """Check if budget is exhausted."""
        return self.total_units >= self.max_units
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current budget statistics."""
        with self._lock:
            return {
                "max_units": self.max_units,
                "total_units": self.total_units,
                "task_lm_calls": self._task_lm_calls,
                "reflection_lm_calls": self._reflection_lm_calls,
                "jev_calls": self._jev_calls,
                "total_input_tokens": self._total_input_tokens,
                "total_output_tokens": self._total_output_tokens,
                "total_cost": self._total_cost,
                "budget_exhausted": self.budget_exhausted,
            }
    
    def get_call_log(self) -> List[Dict[str, Any]]:
        """Get the full call log."""
        with self._lock:
            return self._call_log.copy()
    
    def __call__(self, gepa_state: Any) -> bool:
        """GEPA stop callback: stop when budget is exhausted.
        
        Note: GEPA can overshoot by one iteration as documented in spec.
        """
        return self.budget_exhausted


class CostLimitExceeded(Exception):
    """Raised when cost limit is exceeded."""
    pass


class BudgetEnforcer:
    """Enforces hard cost limits on experiments."""
    
    def __init__(self, max_cost_dollars: float, tracker: BudgetTracker):
        """Initialize budget enforcer.
        
        Args:
            max_cost_dollars: Maximum allowed cost in dollars
            tracker: Budget tracker to monitor
        """
        self.max_cost_dollars = max_cost_dollars
        self.tracker = tracker
    
    def check(self) -> None:
        """Check if cost limit is exceeded and raise exception if so."""
        if self.tracker.total_cost > self.max_cost_dollars:
            raise CostLimitExceeded(
                f"Cost limit exceeded: ${self.tracker.total_cost:.2f} > "
                f"${self.max_cost_dollars:.2f}"
            )
