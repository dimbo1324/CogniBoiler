// The audit log with its filters.

import { useQuery } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";

import { type AuditFilter, fetchAudit } from "@/api/endpoints";
import { queryKeys } from "@/api/queryKeys";
import { Button } from "@/ui/Button";
import { Check, Field, Select, TextInput } from "@/ui/Field";
import { Frame } from "@/ui/Frame";
import { AuditIcon, SearchIcon } from "@/ui/icons";
import { EmptyNote, ErrorOf } from "@/ui/Note";
import { Pager } from "@/ui/Pager";
import { formatDateTime, localInputToMs } from "@/units";

const PAGE = 50;
const METHODS = ["", "GET", "POST", "PATCH", "DELETE", "WS"] as const;
const FIRST_REFUSAL = 400;

const NO_FILTER = { username: "", method: "", endpoint: "", refusals: false, from: "", to: "" };

/** Every sign-in, change and refusal, newest first. The database refuses to change an entry. */
export function AuditLog() {
  const [draft, setDraft] = useState(NO_FILTER);
  const [filter, setFilter] = useState<AuditFilter>({ limit: PAGE, offset: 0 });
  const page = useQuery({
    queryKey: queryKeys.audit(filter),
    queryFn: ({ signal }) => fetchAudit(filter, signal),
  });
  const set = (change: Partial<typeof draft>) => {
    setDraft({ ...draft, ...change });
  };
  const apply = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setFilter({
      username: draft.username.trim(),
      method: draft.method,
      endpoint: draft.endpoint.trim(),
      minStatus: draft.refusals ? FIRST_REFUSAL : null,
      fromMs: localInputToMs(draft.from),
      toMs: localInputToMs(draft.to),
      limit: PAGE,
      offset: 0,
    });
  };
  return (
    <Frame title="Audit log" glyph={AuditIcon}>
      <form
        onSubmit={apply}
        aria-label="Audit filters"
        className="mb-3 grid grid-cols-[repeat(auto-fit,minmax(8.5rem,1fr))] items-end gap-2.5"
      >
        <Field label="User">
          <TextInput
            value={draft.username}
            onChange={(event) => {
              set({ username: event.target.value });
            }}
          />
        </Field>
        <Field label="Method">
          <Select
            value={draft.method}
            onChange={(event) => {
              set({ method: event.target.value });
            }}
          >
            {METHODS.map((method) => (
              <option key={method} value={method}>
                {method || "any"}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Path starts with">
          <TextInput
            value={draft.endpoint}
            placeholder="/api/v1/commands"
            onChange={(event) => {
              set({ endpoint: event.target.value });
            }}
          />
        </Field>
        <Field label="From">
          <TextInput
            type="datetime-local"
            step={1}
            value={draft.from}
            onChange={(event) => {
              set({ from: event.target.value });
            }}
          />
        </Field>
        <Field label="To">
          <TextInput
            type="datetime-local"
            step={1}
            value={draft.to}
            onChange={(event) => {
              set({ to: event.target.value });
            }}
          />
        </Field>
        <Check
          label="Refusals only"
          checked={draft.refusals}
          onChange={(event) => {
            set({ refusals: event.target.checked });
          }}
        />
        <Button type="submit" glyph={SearchIcon}>
          Apply
        </Button>
      </form>
      {page.isError && <ErrorOf error={page.error} />}
      {page.data?.total === 0 && <EmptyNote>No entry answers these filters.</EmptyNote>}
      <table className="data">
        <thead>
          <tr>
            <th scope="col">At</th>
            <th scope="col">Who</th>
            <th scope="col">What</th>
            <th scope="col">Outcome</th>
            <th scope="col" className="number">
              Took
            </th>
          </tr>
        </thead>
        <tbody>
          {page.data?.items.map((entry) => (
            <tr
              key={entry.id}
              data-tone={entry.response_status >= FIRST_REFUSAL ? "warn" : undefined}
            >
              <td className="whitespace-nowrap">{formatDateTime(entry.timestamp_ms)}</td>
              <td>
                {entry.username ?? "—"}
                <div className="text-ink-3">{entry.role ?? "no role"}</div>
              </td>
              <td className="wrap-anywhere">
                <span className="font-mono text-[0.75rem]">
                  {entry.method} {entry.endpoint}
                </span>
                {entry.detail && <div className="text-ink-3">{entry.detail}</div>}
              </td>
              <td>
                {entry.response_status} {entry.outcome}
                <div className="text-ink-3">from {entry.ip_address}</div>
              </td>
              <td className="number whitespace-nowrap">{entry.duration_ms} ms</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Pager
        offset={filter.offset}
        limit={filter.limit}
        total={page.data?.total ?? 0}
        onChange={(offset) => {
          setFilter({ ...filter, offset });
        }}
      />
    </Frame>
  );
}
