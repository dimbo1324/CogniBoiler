// Layers over the console, on the browser's own <dialog>: it keeps the focus inside, makes the
// page behind it inert, closes on Escape and gives the focus back. A dialog stands in the
// middle; a drawer comes in from the right.

import { type ReactNode, useId, useLayoutEffect, useRef } from "react";

import { Button } from "./Button";
import { cn } from "./cn";
import { CloseIcon } from "./icons";

export function Layer({
  kind = "dialog",
  label,
  labelledBy,
  className,
  locked = false,
  onClose,
  children,
}: {
  kind?: "dialog" | "drawer";
  label?: string;
  labelledBy?: string;
  className?: string;
  /** While a command is on its way neither Escape nor the backdrop closes the layer. */
  locked?: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);

  // A layout effect, so that the dialog is closed while it is still in the page: only then
  // does the browser return the focus to where it was.
  useLayoutEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    dialog?.querySelector<HTMLElement>("[data-first]")?.focus();
    return () => {
      dialog?.close();
    };
  }, []);

  return (
    // biome-ignore lint/a11y/useKeyWithClickEvents: Escape is the keyboard's way and comes as `cancel`
    <dialog
      ref={ref}
      aria-label={label}
      aria-labelledby={labelledBy}
      className={cn("layer", kind, className)}
      onCancel={(event) => {
        event.preventDefault();
        if (!locked) {
          onClose();
        }
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget && !locked) {
          onClose();
        }
      }}
    >
      {children}
    </dialog>
  );
}

/** A layer with a title bar. */
export function TitledLayer({
  title,
  subtitle,
  kind,
  className,
  onClose,
  children,
}: {
  title: string;
  subtitle?: ReactNode;
  kind?: "dialog" | "drawer";
  className?: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const titleId = useId();
  return (
    <Layer kind={kind} labelledBy={titleId} className={className} onClose={onClose}>
      <div className="layer-sheet">
        <header className="flex items-start justify-between gap-4 px-5 pt-4 pb-3">
          <div>
            <h2 id={titleId} className="text-base font-semibold">
              {title}
            </h2>
            {subtitle && <p className="text-ink-2">{subtitle}</p>}
          </div>
          <Button weight="quiet" glyph={CloseIcon} name="Close" onClick={onClose} />
        </header>
        <div className="min-h-0 overflow-auto px-5 pt-1 pb-5">{children}</div>
      </div>
    </Layer>
  );
}

/**
 * Every command that reaches the plant asks first. The dialog says what will change; Escape or
 * the backdrop cancels, except while the command is on its way.
 */
export function ConfirmDialog({
  title,
  children,
  confirmLabel,
  danger = false,
  busy = false,
  onConfirm,
  onCancel,
}: {
  title: string;
  children: ReactNode;
  confirmLabel: string;
  danger?: boolean;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const titleId = useId();
  return (
    <Layer labelledBy={titleId} className="w-[min(28rem,92vw)]" locked={busy} onClose={onCancel}>
      <div className={cn("layer-sheet gap-3 p-5", danger && "border-t-2 border-t-crit")}>
        <h2 id={titleId} className="text-base font-semibold">
          {title}
        </h2>
        <div className="text-ink-2">{children}</div>
        <div className="flex justify-end gap-2 pt-1">
          <Button onClick={onCancel} disabled={busy}>
            Cancel
          </Button>
          <Button
            data-first
            weight={danger ? "danger" : "primary"}
            onClick={onConfirm}
            disabled={busy}
          >
            {confirmLabel}
          </Button>
        </div>
      </div>
    </Layer>
  );
}
