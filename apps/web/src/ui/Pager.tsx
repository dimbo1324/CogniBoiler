// The way through a list that comes page by page.

import { Button } from "./Button";
import { BackIcon, OnwardIcon } from "./icons";

/** Which part of a long list is shown, and the way to its neighbours. */
export function Pager({
  offset,
  limit,
  total,
  onChange,
}: {
  offset: number;
  limit: number;
  total: number;
  onChange: (offset: number) => void;
}) {
  if (total <= limit && offset === 0) {
    return null;
  }
  return (
    <nav className="mt-3 flex items-center justify-end gap-2" aria-label="Pages">
      <span className="text-ink-2">
        {offset + 1}–{Math.min(offset + limit, total)} of {total}
      </span>
      <Button
        small
        glyph={BackIcon}
        name="Previous page"
        disabled={offset === 0}
        onClick={() => {
          onChange(Math.max(offset - limit, 0));
        }}
      />
      <Button
        small
        glyph={OnwardIcon}
        name="Next page"
        disabled={offset + limit >= total}
        onClick={() => {
          onChange(offset + limit);
        }}
      />
    </nav>
  );
}
