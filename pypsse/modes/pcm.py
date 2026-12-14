"""Independent AC operating points for production cost studies."""

from math import isclose, isfinite

from pypsse.models import MdaoInput
from pypsse.modes.static import Static
from pypsse.utils.dc2ac.dc_ac_algorithm import DC2ACconverter


class ProductionCostModel(Static):
    """Steady-state solves with checked asset updates and convergence recovery."""

    def reload(self) -> None:
        settings = self.settings.simulation
        if settings.case_study:
            ierr = self.psse.case(str(settings.case_study))
        elif settings.raw_file:
            ierr = self.psse.read(0, str(settings.raw_file))
        else:
            msg = "PCM requires a SAV or RAW case"
            raise ValueError(msg)
        if ierr:
            msg = f"Cannot restore PCM case: PSS/E code {ierr}"
            raise RuntimeError(msg)

    def apply_input(self, update: MdaoInput) -> None:
        """Change an existing asset without silently ignoring failed updates."""
        kind, bus, asset = update.asset_type.value, update.asset_bus, update.asset_id
        if kind not in ("Machine", "Load"):
            msg = f"Unsupported PCM input: {kind}"
            raise ValueError(msg)
        read = self.psse.macint if kind == "Machine" else self.psse.lodint
        ierr, status = read(bus, asset, "STATUS")
        if ierr or status != 1:
            msg = f"Missing or offline {kind} {bus}/{asset}: PSS/E code {ierr}"
            raise ValueError(msg)
        self.update_object(kind, bus, asset, update.attributes, checked=True)
        if "realar1" in update.attributes:
            if kind == "Machine":
                actual = self._checked(self.psse.macdat(bus, asset, "P"), f"P at {bus}/{asset}")
            else:
                code, power = self.psse.loddt2(bus, asset, "MVA", "NOM")
                actual = self._checked((code, power.real if power is not None else None), f"load at {bus}/{asset}")
            if not isclose(actual, update.attributes["realar1"], rel_tol=1e-6, abs_tol=1e-5):
                msg = f"MW readback mismatch at {kind} {bus}/{asset}: {actual}"
                raise RuntimeError(msg)

    def resolve_step(self) -> None:
        ierr = self.psse.fnsl()
        if ierr:
            msg = f"PCM fnsl failed: PSS/E code {ierr}"
            raise RuntimeError(msg)
        if self.psse.solved():
            helper = DC2ACconverter(self.psse, self, self.settings, self.raw_data)
            # The full DC-to-AC conversion can change the requested dispatch and add generators.
            # Retry only its fixed-case solve, never substitute a different operating point.
            helper.if_solved(1, 5)
            code = self.psse.solved()
            if code:
                msg = f"PCM did not converge: PSS/E code {code}"
                raise RuntimeError(msg)

    def step(self, _t: float = 0.0) -> None:
        self.resolve_step()
        self.time += self.incTime

    def read_period(self, buses: list[int], slack: list[tuple[int, str]]) -> dict:
        """Read selected quantities with explicit errors instead of missing-value defaults."""
        result = {}
        for bus, asset in slack:
            if self.psse.busint(bus, "TYPE") != (0, 3) or self.psse.macint(bus, asset, "STATUS") != (0, 1):
                msg = f"Expected an online swing machine at {bus}/{asset}"
                raise ValueError(msg)
        if buses and "PU" in (self.export_settings.buses or []):
            result["voltage"] = [self._checked(self.psse.busdat(bus, "PU"), f"PU at {bus}") for bus in buses]
        for quantity, key in (("P", "slack_mw"), ("Q", "slack_mvar")):
            if slack and quantity in (self.export_settings.machines or []):
                result[key] = sum(
                    self._checked(self.psse.macdat(bus, asset, quantity), f"{quantity} at {bus}/{asset}")
                    for bus, asset in slack
                )
        return result

    @staticmethod
    def _checked(response: tuple, label: str) -> float:
        code, value = response
        if code or value is None or not isfinite(value):
            msg = f"Invalid {label}: PSS/E code {code}, value {value}"
            raise RuntimeError(msg)
        return value
