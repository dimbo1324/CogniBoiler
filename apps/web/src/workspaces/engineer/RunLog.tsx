// The log of what was done to the plant.

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { fetchScenarioRuns } from "@/api/endpoints";
import { queryKeys } from "@/api/queryKeys";
import { EmptyNote, ErrorOf } from "@/ui/Note";
import { Pager } from "@/ui/Pager";
import { formatDateTime, formatDuration } from "@/units";
import { scenarioName } from "@/words/instruments";

const PAGE = 20;
const WHAT: Record<string, string> = {
  scenario: "Scenario loaded",
  fault_injected: "Fault injected",
  fault_cleared: "Fault cleared",
};

/** Who did what to the plant. The gateway keeps this log; nobody can change it. */
export function RunLog() {
  const [offset, setOffset] = useState(0);
  const runs = useQuery({
    queryKey: queryKeys.simulation.runs(offset),
    queryFn: ({ signal }) => fetchScenarioRuns(PAGE, offset, signal),
  });
  if (runs.isError) {
    return <ErrorOf error={runs.error} />;
  }
  if (runs.data?.total === 0) {
    return <EmptyNote>Nothing was done to the plant yet.</EmptyNote>;
  }
  return (
    <>
      <table className="data">
        <thead>
          <tr>
            <th scope="col">At</th>
            <th scope="col">By</th>
            <th scope="col">What</th>
            <th scope="col">Scenario</th>
            <th scope="col" className="number">
              Plant time
            </th>
          </tr>
        </thead>
        <tbody>
          {runs.data?.items.map((item) => (
            <tr key={item.id}>
              <td className="whitespace-nowrap">{formatDateTime(item.at_ms)}</td>
              <td>{item.username}</td>
              <td>
                {WHAT[item.kind] ?? item.kind}
                {item.fault_label && <div className="text-ink-3">{item.fault_label}</div>}
              </td>
              <td>{scenarioName(item.scenario)}</td>
              <td className="number">{formatDuration(item.simulation_time_s)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Pager offset={offset} limit={PAGE} total={runs.data?.total ?? 0} onChange={setOffset} />
    </>
  );
}
