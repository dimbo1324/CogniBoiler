// Short notices in the corner of the window: the answer to a command, a layout without room.
// A good one goes away by itself; a refusal stays until somebody has read it.

import { create } from "zustand";

export type NoticeTone = "ok" | "info" | "crit";

export interface Notice {
  id: number;
  tone: NoticeTone;
  title: string;
  text?: string;
}

interface NoticeState {
  notices: readonly Notice[];
  dismiss: (id: number) => void;
}

const SHOWN_MS = 6_000;
/** More would cover the workspace; the oldest gives way. */
const MOST = 4;

let nextId = 1;

export const useNotices = create<NoticeState>()((set) => ({
  notices: [],
  dismiss: (id) => {
    set((state) => ({ notices: state.notices.filter((notice) => notice.id !== id) }));
  },
}));

export function notify(notice: Omit<Notice, "id">): void {
  const id = nextId;
  nextId += 1;
  useNotices.setState((state) => ({
    notices: [...state.notices, { ...notice, id }].slice(-MOST),
  }));
  if (notice.tone !== "crit") {
    setTimeout(() => {
      useNotices.getState().dismiss(id);
    }, SHOWN_MS);
  }
}
