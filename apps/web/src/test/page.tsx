// A page for one workspace: what the shell would put around it, and the steps every test of a
// workspace takes on it.

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { MemoryRouter, useLocation } from "react-router";

import { StandingContext } from "@/deck/workspace";
import { OverviewIcon } from "@/ui/icons";

const STANDING = {
  number: 1,
  workspace: {
    path: "/",
    name: "Under test",
    title: "Under test",
    purpose: "The workspace of this test",
    glyph: OverviewIcon,
    Content: () => null,
  },
};

/** Failures show at once instead of after three tries. */
export function testClient(): QueryClient {
  return new QueryClient({ defaultOptions: { queries: { retry: false } } });
}

function Address() {
  return <span data-testid="address">{useLocation().pathname}</span>;
}

export function renderWorkspace(node: ReactNode, client = testClient()) {
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <StandingContext value={STANDING}>{node}</StandingContext>
        <Address />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

export function region(name: string): HTMLElement {
  return screen.getByRole("region", { name });
}

export function button(scope: HTMLElement, name: string | RegExp): HTMLButtonElement {
  return within(scope).getByRole("button", { name });
}

export async function retype(input: HTMLElement, text: string): Promise<void> {
  await userEvent.clear(input);
  if (text !== "") {
    await userEvent.type(input, text);
  }
}

/** Answer the question that is open. */
export async function answer(label: string): Promise<void> {
  await userEvent.click(button(screen.getByRole("dialog"), label));
}
