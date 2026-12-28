// The heading of a workspace: its number, its name, what it is for, its own controls, and the
// shelf of its board.

import type { ReactNode } from "react";

import { twoDigits, useStanding } from "./workspace";

export function WorkspaceHead({ tools, children }: { tools?: ReactNode; children?: ReactNode }) {
  const { workspace, number } = useStanding();
  return (
    <div className="workspace-head">
      <span className="font-mono text-[0.75rem] font-semibold text-accent" aria-hidden="true">
        {twoDigits(number)}
      </span>
      <h2 className="shrink-0 text-[0.9375rem] font-semibold">{workspace.title}</h2>
      <p className="hidden min-w-0 truncate text-ink-3 xl:block">{workspace.purpose}</p>
      {tools}
      {children}
    </div>
  );
}
