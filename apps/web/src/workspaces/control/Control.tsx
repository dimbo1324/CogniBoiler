// The unit in the operator's hands. Every command says first what it will change and runs only
// after a second click; the PLC may still refuse it, and then says why.

import { queryKeys } from "@/api/queryKeys";
import { Board, type TileSpec } from "@/board/Board";
import { CommandLines } from "@/commands/CommandLines";
import { useCommand } from "@/commands/useCommand";
import { WorkspaceHead } from "@/deck/WorkspaceHead";
import { useLive } from "@/live/LiveProvider";
import { useCan } from "@/session/SessionProvider";
import {
  ControlIcon,
  EmergencyStopIcon,
  EventsIcon,
  HistoryIcon,
  PlcIcon,
  PowerIcon,
  PressureIcon,
} from "@/ui/icons";
import { EmptyNote } from "@/ui/Note";
import { LoadTile } from "./LoadTile";
import { LoopsTile } from "./LoopsTile";
import { ModeTile } from "./ModeTile";
import { PlcEvents } from "./PlcEvents";
import { SetpointsTile } from "./SetpointsTile";
import { StopTile } from "./StopTile";
import { ValvesTile } from "./ValvesTile";

export function Control() {
  const { plc, plant, events } = useLive();
  const { ask, dialog } = useCommand(queryKeys.plc.all);
  const maySetpoints = useCan("set_setpoints");

  if (plc === null) {
    return (
      <>
        <WorkspaceHead />
        <div className="p-4">
          <EmptyNote status>Waiting for the PLC…</EmptyNote>
        </div>
      </>
    );
  }
  const specs: TileSpec[] = [
    {
      id: "load",
      title: "Load",
      glyph: PowerIcon,
      at: [0, 0, 4, 4],
      least: [3, 3],
      content: <LoadTile plc={plc} powerW={plant?.turbine.electrical_power_w ?? null} ask={ask} />,
    },
    {
      id: "mode",
      title: "Mode",
      glyph: PlcIcon,
      at: maySetpoints ? [4, 0, 3, 2] : [4, 0, 3, 3],
      least: [3, 2],
      content: <ModeTile plc={plc} ask={ask} />,
    },
    {
      id: "stop",
      title: "Emergency stop",
      glyph: EmergencyStopIcon,
      // High enough for the reset button under everything it waits for.
      at: maySetpoints ? [4, 2, 3, 3] : [4, 3, 3, 5],
      least: [3, 3],
      content: <StopTile plc={plc} ask={ask} />,
    },
    {
      id: "valves",
      title: "Manual valves",
      glyph: ControlIcon,
      at: [7, 0, 5, 4],
      least: [3, 3],
      content: <ValvesTile plc={plc} ask={ask} />,
    },
    {
      id: "loops",
      title: "Control loops",
      glyph: PlcIcon,
      at: [7, 4, 5, 4],
      least: [4, 2],
      content: <LoopsTile plc={plc} />,
    },
    {
      id: "commands",
      title: "Commands given here",
      label: "Commands",
      glyph: HistoryIcon,
      at: maySetpoints ? [4, 5, 3, 3] : [0, 4, 4, 4],
      least: [2, 2],
      content: <CommandLines />,
    },
    {
      id: "events",
      title: "PLC events",
      glyph: EventsIcon,
      at: [7, 4, 3, 3],
      least: [2, 2],
      shelved: true,
      content: <PlcEvents events={events} />,
    },
  ];
  if (maySetpoints) {
    specs.push({
      id: "setpoints",
      title: "Setpoints",
      glyph: PressureIcon,
      at: [0, 4, 4, 4],
      least: [3, 3],
      content: <SetpointsTile plc={plc} ask={ask} />,
    });
  }
  return (
    <>
      <Board id="control" specs={specs} />
      {dialog}
    </>
  );
}
