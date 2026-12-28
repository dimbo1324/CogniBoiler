// The one home of "confirm, run, say what came of it": the question, the request, the notice in
// the corner, the line in the log, and the refresh of what the command changed.

import { type QueryKey, useMutation, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useState } from "react";

import { describeError } from "@/api/http";
import { notify } from "@/store/notices";
import { ConfirmDialog } from "@/ui/Dialog";
import { commandAnswered, commandGiven } from "./log";

/** What the gateway or the PLC answers to a command. */
export interface Answer {
  accepted: boolean;
  reason: string;
}

export interface Command {
  /** What it does, for the question, the notice and the log: "Set the load to 300.0 MW". */
  title: string;
  /** What will change, in the question. */
  body: ReactNode;
  confirmLabel: string;
  danger?: boolean;
  run: () => Promise<unknown>;
  onDone?: () => void;
}

function refusalOf(answer: unknown): string | null {
  const { accepted, reason } = (answer ?? {}) as Partial<Answer>;
  return accepted === false ? reason || "No reason was given." : null;
}

export function useCommand(changes: QueryKey) {
  const queryClient = useQueryClient();
  const [asking, setAsking] = useState<Command | null>(null);
  const { mutate, isPending } = useMutation({
    mutationFn: async ({ title, run }: Pick<Command, "title" | "run">) => {
      const id = commandGiven(title);
      try {
        const refusal = refusalOf(await run());
        commandAnswered(id, refusal === null ? "accepted" : "refused", refusal ?? "");
        return refusal;
      } catch (error) {
        const reason = describeError(error);
        commandAnswered(id, "refused", reason);
        return reason;
      }
    },
    onSuccess: (refusal, { title }) => {
      notify(
        refusal === null
          ? { tone: "ok", title }
          : { tone: "crit", title: `Refused: ${title}`, text: refusal },
      );
    },
    onSettled: () => queryClient.invalidateQueries({ queryKey: changes }),
  });

  const dialog = asking && (
    <ConfirmDialog
      title={asking.title}
      confirmLabel={asking.confirmLabel}
      danger={asking.danger}
      busy={isPending}
      onCancel={() => {
        setAsking(null);
      }}
      onConfirm={() => {
        const { onDone } = asking;
        mutate(asking, {
          onSuccess: (refusal) => {
            if (refusal === null) {
              onDone?.();
            }
          },
          onSettled: () => {
            setAsking(null);
          },
        });
      }}
    >
      {asking.body}
    </ConfirmDialog>
  );

  return {
    /** Ask first, then run. */
    ask: setAsking,
    /** Run at once: for what can be undone with the next click. */
    runNow: (title: string, run: () => Promise<unknown>) => {
      mutate({ title, run });
    },
    busy: isPending,
    dialog,
  };
}

export type Ask = (command: Command) => void;
