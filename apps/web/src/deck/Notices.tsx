// The corner where short notices stand, newest at the bottom.

import { type NoticeTone, useNotices } from "@/store/notices";
import { Button } from "@/ui/Button";
import { cn } from "@/ui/cn";
import { Icon, type IconGlyph } from "@/ui/Icon";
import { CloseIcon, InfoIcon, OkIcon, RefusedIcon } from "@/ui/icons";

const LOOK: Record<NoticeTone, { glyph: IconGlyph; edge: string; tone: "ok" | "accent" | "crit" }> =
  {
    ok: { glyph: OkIcon, edge: "border-l-ok", tone: "ok" },
    info: { glyph: InfoIcon, edge: "border-l-accent", tone: "accent" },
    crit: { glyph: RefusedIcon, edge: "border-l-crit", tone: "crit" },
  };

export function Notices() {
  const notices = useNotices((state) => state.notices);
  const dismiss = useNotices((state) => state.dismiss);
  return (
    <ul
      aria-label="Notices"
      className="pointer-events-none fixed right-4 bottom-20 z-50 flex w-[min(22rem,90vw)] flex-col gap-2"
    >
      {notices.map(({ id, tone, title, text }) => {
        const look = LOOK[tone];
        return (
          <li
            key={id}
            role={tone === "crit" ? "alert" : "status"}
            className={cn(
              "pointer-events-auto flex items-start gap-2 rounded-lg border border-l-3 border-line bg-raised py-2 pr-1.5 pl-3 shadow-(--lift)",
              look.edge,
            )}
          >
            <Icon glyph={look.glyph} tone={look.tone} className="mt-0.5" />
            <div className="min-w-0 flex-1">
              <p className="font-semibold">{title}</p>
              {text && <p className="text-ink-2">{text}</p>}
            </div>
            <Button
              small
              weight="quiet"
              glyph={CloseIcon}
              name="Dismiss"
              onClick={() => {
                dismiss(id);
              }}
            />
          </li>
        );
      })}
    </ul>
  );
}
