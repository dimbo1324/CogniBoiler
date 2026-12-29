// The states the plant can start from.

import { useQuery } from "@tanstack/react-query";

import { fetchScenarios, loadScenario } from "@/api/endpoints";
import { queryKeys } from "@/api/queryKeys";
import type { Ask } from "@/commands/useCommand";
import { Badge } from "@/ui/Badge";
import { Button } from "@/ui/Button";
import { ErrorOf } from "@/ui/Note";

/** Where the plant can start from. */
export function ScenarioTile({ ask }: { ask: Ask }) {
  const scenarios = useQuery({
    queryKey: queryKeys.simulation.scenarios,
    queryFn: ({ signal }) => fetchScenarios(signal),
  });
  const { current } = scenarios.data ?? {};
  return (
    <>
      {scenarios.isError && <ErrorOf error={scenarios.error} />}
      <ul className="rows">
        {scenarios.data?.scenarios.map(({ name, title, description }) => (
          <li
            key={name}
            data-testid={`scenario-${name}`}
            className="flex items-start justify-between gap-2 rounded-md border border-line bg-raised px-2.5 py-2"
          >
            <div>
              <p className="flex items-center gap-2 font-semibold">
                {title}
                {name === current && <Badge tone="accent">runs now</Badge>}
              </p>
              <p className="text-ink-2">{description}</p>
            </div>
            <Button
              small
              onClick={() => {
                ask({
                  title: `Load “${title}”`,
                  body: (
                    <p>
                      The plant starts again from this state and its clock from zero. Active faults
                      go away.
                    </p>
                  ),
                  confirmLabel: "Load scenario",
                  danger: true,
                  run: () => loadScenario(name),
                });
              }}
            >
              Load…
            </Button>
          </li>
        ))}
      </ul>
    </>
  );
}
