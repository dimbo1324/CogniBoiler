// The other side of the console: the plant itself. An engineer sets its pace, breaks and
// repairs it, and starts it from another state.

import { queryKeys } from "@/api/queryKeys";
import { Board } from "@/board/Board";
import { useCommand } from "@/commands/useCommand";
import { useLive } from "@/live/LiveProvider";
import { Badge } from "@/ui/Badge";
import { AuditIcon, EngineerIcon, HealthIcon, UnitIcon, WarningIcon } from "@/ui/icons";
import { EmptyNote } from "@/ui/Note";
import { ActiveFaults } from "./ActiveFaults";
import { InjectTile } from "./InjectTile";
import { RunLog } from "./RunLog";
import { ScenarioTile } from "./ScenarioTile";
import { SimulationTile } from "./SimulationTile";

export function Engineer() {
  const { plant } = useLive();
  const { ask, runNow, dialog } = useCommand(queryKeys.simulation.all);
  const faults = plant?.faults ?? [];
  return (
    <>
      <Board
        id="engineer"
        specs={[
          {
            id: "simulation",
            title: "Simulation",
            glyph: EngineerIcon,
            at: [0, 0, 4, 4],
            least: [3, 3],
            content: plant ? (
              <SimulationTile status={plant.simulation} run={runNow} />
            ) : (
              <EmptyNote status>Waiting for the plant…</EmptyNote>
            ),
          },
          {
            id: "faults",
            title: "Inject a fault",
            label: "Faults",
            glyph: WarningIcon,
            at: [4, 0, 4, 4],
            least: [3, 3],
            content: <InjectTile plant={plant} ask={ask} />,
          },
          {
            id: "active",
            title: "Active faults",
            glyph: HealthIcon,
            badge: faults.length > 0 && <Badge tone="warn">{faults.length}</Badge>,
            at: [0, 4, 4, 4],
            least: [3, 2],
            content: <ActiveFaults faults={faults} ask={ask} />,
          },
          {
            id: "scenarios",
            title: "Scenarios",
            glyph: UnitIcon,
            at: [8, 0, 4, 8],
            least: [3, 3],
            tall: true,
            content: <ScenarioTile ask={ask} />,
          },
          {
            id: "log",
            title: "Scenario and fault log",
            glyph: AuditIcon,
            at: [4, 4, 4, 4],
            least: [4, 2],
            content: <RunLog />,
          },
        ]}
      />
      {dialog}
    </>
  );
}
