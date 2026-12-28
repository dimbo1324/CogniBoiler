// What the early diagnosis says right now, in one place for the overview and its own workspace.

import type { Diagnosis, Insight } from "@/api/types";
import { useLive } from "@/live/LiveProvider";
import { Badge, type BadgeTone } from "@/ui/Badge";
import { cn } from "@/ui/cn";
import { Meter } from "@/ui/Facts";
import type { IconGlyph, Tone } from "@/ui/Icon";
import { Icon } from "@/ui/Icon";
import { DiagnosisIcon, OkIcon, PendingIcon, WarningIcon } from "@/ui/icons";
import { EmptyNote } from "@/ui/Note";
import { formatDateTime, formatReading, fractionToPercent } from "@/units";
import { sentence } from "@/words/instruments";

interface Look {
  word: string;
  title: string;
  badge: BadgeTone;
  tone: Tone;
  glyph: IconGlyph;
}

function lookOf(diagnosis: Diagnosis): Look {
  switch (diagnosis.state) {
    case "suspected":
      return {
        word: "suspicion",
        title: diagnosis.title ?? "Something is wrong",
        badge: "warn",
        tone: "warn",
        glyph: WarningIcon,
      };
    case "healthy":
      return {
        word: "healthy",
        title: "Nothing unusual",
        badge: "ok",
        tone: "ok",
        glyph: OkIcon,
      };
    case "blind":
      return {
        word: "blind",
        title: "An instrument has failed",
        badge: "warn",
        tone: "warn",
        glyph: WarningIcon,
      };
    case "standby":
      return {
        word: "standing by",
        title: "Standing by",
        badge: "neutral",
        tone: "muted",
        glyph: PendingIcon,
      };
  }
}

/** The state in a word, for a title bar. */
export function DiagnosisBadge() {
  const { insight } = useLive();
  if (!insight?.available || insight.diagnosis === null) {
    return <Badge>{insight === null ? "—" : "not running"}</Badge>;
  }
  const look = lookOf(insight.diagnosis);
  return <Badge tone={look.badge}>{look.word}</Badge>;
}

export function NoDiagnosis({ insight }: { insight: Insight | null }) {
  return (
    <EmptyNote glyph={DiagnosisIcon} status>
      {insight === null || insight.available
        ? "Waiting for the first word of the early diagnosis…"
        : "The diagnosis service is not running. Everything else works without it."}
    </EmptyNote>
  );
}

function percent(share: number | null): string {
  return `${formatReading(share === null ? null : fractionToPercent(share), 0)} %`;
}

export function DiagnosisState({ brief = false }: { brief?: boolean }) {
  const { insight } = useLive();
  const diagnosis = insight?.available ? insight.diagnosis : null;
  if (diagnosis === null || diagnosis === undefined) {
    return <NoDiagnosis insight={insight} />;
  }
  const look = lookOf(diagnosis);
  const found = diagnosis.state === "suspected";
  return (
    <div className="flex flex-col gap-2.5" data-testid="diagnosis" data-state={diagnosis.state}>
      <div className="flex items-start gap-2.5">
        <Icon glyph={look.glyph} tone={look.tone} className={cn("mt-0.5", !brief && "size-6")} />
        <div className="min-w-0">
          <p className={cn("leading-snug font-semibold", brief ? "text-[0.9375rem]" : "text-xl")}>
            {look.title}
          </p>
          {found && (
            <p className="text-ink-2">
              {percent(diagnosis.confidence)} sure, since {formatDateTime(diagnosis.since_ms)}
            </p>
          )}
          {diagnosis.state === "healthy" && (
            <p className="text-ink-2">The readings fit each other as in a healthy unit.</p>
          )}
          {diagnosis.reason && <p className="text-ink-2">{sentence(diagnosis.reason)}.</p>}
        </div>
      </div>
      {found && diagnosis.advice && (
        <p className="border-l-2 border-accent pl-2.5">
          <strong className="font-semibold">Look first: </strong>
          {diagnosis.advice}
        </p>
      )}
      {!brief && diagnosis.suspicion !== null && (
        <div>
          <p className="mb-1 flex justify-between text-[0.75rem] text-ink-2">
            <span>Suspicion now</span>
            <span>{percent(diagnosis.suspicion)}</span>
          </p>
          <Meter
            name="Suspicion now"
            value={diagnosis.suspicion}
            tone={found ? "warn" : "accent"}
          />
        </div>
      )}
      {!brief && (
        <p className="text-[0.75rem] text-ink-3">
          Advice only. Nothing in the platform acts on it; what to do is the operator's decision.
        </p>
      )}
    </div>
  );
}
