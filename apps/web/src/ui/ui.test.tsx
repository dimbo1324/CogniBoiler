import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "@/api/http";
import { Badge } from "./Badge";
import { Button } from "./Button";
import { ConfirmDialog, TitledLayer } from "./Dialog";
import { Facts, Meter } from "./Facts";
import { Field, NumberField, Select, TextInput } from "./Field";
import { Frame } from "./Frame";
import { Icon } from "./Icon";
import { CriticalIcon, OkIcon } from "./icons";
import { EmptyNote, ErrorNote, ErrorOf, InfoNote } from "./Note";
import { Pager } from "./Pager";
import { Segments } from "./Segments";

afterEach(cleanup);

describe("Icon", () => {
  it("is invisible to assistive technology and carries its tone in a class", () => {
    const { container } = render(<Icon glyph={OkIcon} tone="ok" />);
    const svg = container.querySelector("svg");
    expect(svg?.getAttribute("aria-hidden")).toBe("true");
    expect(svg?.getAttribute("focusable")).toBe("false");
    expect(svg?.getAttribute("class")).toContain("text-ok");
    expect(svg?.getAttribute("class")).not.toContain("animate-spin");
  });

  it("spins only when asked", () => {
    const { container } = render(<Icon glyph={OkIcon} spin />);
    expect(container.querySelector("svg")?.getAttribute("class")).toContain("animate-spin");
  });
});

describe("Button", () => {
  it("without words has a name, which is its tooltip too, and never submits a form", () => {
    render(<Button glyph={OkIcon} name="Settings" />);
    const button = screen.getByRole<HTMLButtonElement>("button", { name: "Settings" });
    expect(button.title).toBe("Settings");
    expect(button.type).toBe("button");
  });
});

describe("Badge", () => {
  it("reads as its word alone, and is announced when it has a name", () => {
    const { rerender } = render(<Badge>PLC —</Badge>);
    expect(screen.getByText("PLC —")).toBeDefined();
    expect(screen.queryByRole("status")).toBeNull();
    rerender(
      <Badge tone="ok" glyph={OkIcon} label="Live data connection">
        Live
      </Badge>,
    );
    const badge = screen.getByRole("status", { name: "Live data connection" });
    expect(badge.textContent).toBe("Live");
    expect(badge.className).toContain("text-ok");
  });
});

describe("Frame", () => {
  it("names its region after its title, and takes a name of its own", () => {
    const { rerender } = render(<Frame title="Active alarms">body</Frame>);
    expect(screen.getByRole("region", { name: "Active alarms" })).toBeDefined();
    expect(screen.getByRole("heading", { name: "Active alarms" })).toBeDefined();
    rerender(
      <Frame title="Right now" label="Early diagnosis">
        body
      </Frame>,
    );
    expect(screen.getByRole("region", { name: "Early diagnosis" })).toBeDefined();
    expect(screen.getByRole("heading", { name: "Right now" })).toBeDefined();
  });

  it("puts a badge inside the heading and actions beside it", () => {
    render(
      <Frame
        title="PLC"
        glyph={OkIcon}
        badge={<span>AUTO</span>}
        actions={<button type="button">all</button>}
        className="tile"
      >
        <p>body</p>
      </Frame>,
    );
    const region = screen.getByRole("region", { name: "PLC" });
    expect(region.className).toBe("frame tile");
    expect(within(region).getByRole("heading").textContent).toBe("PLCAUTO");
    expect(within(region).getByRole("button", { name: "all" })).toBeDefined();
  });
});

describe("notes", () => {
  it("read exactly as their words, with no blank from the glyph", () => {
    render(<ErrorNote>Alarms are unavailable.</ErrorNote>);
    expect(screen.getByRole("alert").textContent).toBe("Alarms are unavailable.");
  });

  it("can stand as a status instead of interrupting", () => {
    render(
      <ErrorNote glyph={CriticalIcon} standing>
        Tripped by hand
      </ErrorNote>,
    );
    expect(screen.getByRole("status").textContent).toBe("Tripped by hand");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("announce an empty tile only when asked to", () => {
    const { rerender } = render(<EmptyNote>No alarm stands.</EmptyNote>);
    expect(screen.queryByRole("status")).toBeNull();
    expect(screen.getByText("No alarm stands.")).toBeDefined();
    rerender(<EmptyNote status>Waiting for the plant…</EmptyNote>);
    expect(screen.getByRole("status").textContent).toBe("Waiting for the plant…");
  });

  it("frame a remark", () => {
    render(<InfoNote>There is no workspace at this address.</InfoNote>);
    expect(screen.getByRole("status").textContent).toBe("There is no workspace at this address.");
  });

  it("explain a gateway failure through the shared description", () => {
    const error = new ApiError({
      status: 503,
      code: "upstream.unavailable",
      title: "Service unavailable",
      detail: "Historian is unavailable.",
      errors: [{ location: "body.load_w", message: "too large" }],
      retryAfterS: null,
    });
    render(<ErrorOf error={error} />);
    expect(screen.getByRole("alert").textContent).toBe(
      "Historian is unavailable. body.load_w: too large",
    );
  });
});

describe("Field", () => {
  it("ties the control to its label and to the note under it", () => {
    const { rerender } = render(
      <Field label="Username" hint="3 to 64 letters">
        <TextInput />
      </Field>,
    );
    const input = screen.getByLabelText("Username");
    const note = () => document.getElementById(input.getAttribute("aria-describedby") ?? "");
    expect(note()?.textContent).toBe("3 to 64 letters");
    rerender(
      <Field label="Username" hint="3 to 64 letters" error="Taken.">
        <TextInput />
      </Field>,
    );
    expect(note()?.textContent).toBe("Taken.");
  });

  it("labels a list the same way", () => {
    render(
      <Field label="Role">
        <Select>
          <option>viewer</option>
        </Select>
      </Field>,
    );
    expect(screen.getByRole("combobox", { name: "Role" })).toBeDefined();
  });

  it("says what a number may be when it is not", () => {
    const field = (valid: boolean) => (
      <NumberField
        label="New demand"
        unit="MW"
        value="301"
        valid={valid}
        range={[0, 300]}
        step={1}
        hint="now 250"
        onChange={vi.fn()}
      />
    );
    const { rerender, container } = render(field(true));
    expect(container.textContent).toContain("now 250");
    rerender(field(false));
    expect(screen.getByLabelText("New demand [MW]").getAttribute("aria-invalid")).toBe("true");
    expect(container.textContent).toContain("0–300 MW");
  });
});

describe("Segments", () => {
  it("shows which one is chosen and hands over the other", async () => {
    const onChoose = vi.fn();
    const options = [
      { value: "auto", label: "AUTO" },
      { value: "manual", label: "MANUAL" },
    ] as const;
    render(<Segments name="PLC mode" options={options} value="auto" onChoose={onChoose} />);
    const group = screen.getByRole("group", { name: "PLC mode" });
    expect(within(group).getByRole("button", { name: "AUTO", pressed: true })).toBeDefined();
    await userEvent.click(within(group).getByRole("button", { name: "MANUAL", pressed: false }));
    expect(onChoose).toHaveBeenCalledWith("manual");
  });
});

describe("Facts and Meter", () => {
  it("are a list of names and values", () => {
    render(<Facts facts={[{ name: "Scenario", value: "Nominal load", testId: "scenario" }]} />);
    expect(screen.getByRole("term").textContent).toBe("Scenario");
    expect(screen.getByTestId("scenario").textContent).toBe("Nominal load");
  });

  it("give a share as a percentage and keep it between nothing and all", () => {
    render(<Meter name="Suspicion now" value={1.2} />);
    expect(screen.getByRole<HTMLMeterElement>("meter", { name: "Suspicion now" }).value).toBe(100);
  });
});

describe("Pager", () => {
  const go = (name: string) => screen.getByRole<HTMLButtonElement>("button", { name });

  it("shows the range and moves by one page", () => {
    const onChange = vi.fn();
    render(<Pager offset={50} limit={50} total={120} onChange={onChange} />);
    expect(screen.getByText("51–100 of 120")).toBeDefined();
    fireEvent.click(go("Next page"));
    fireEvent.click(go("Previous page"));
    expect(onChange.mock.calls).toEqual([[100], [0]]);
  });

  it("disables what leads nowhere, and is not there for a single page", () => {
    const { rerender, container } = render(
      <Pager offset={0} limit={50} total={60} onChange={vi.fn()} />,
    );
    expect(go("Previous page").disabled).toBe(true);
    rerender(<Pager offset={50} limit={50} total={60} onChange={vi.fn()} />);
    expect(go("Next page").disabled).toBe(true);
    rerender(<Pager offset={0} limit={50} total={50} onChange={vi.fn()} />);
    expect(container.textContent).toBe("");
  });

  it("never goes before the first row", () => {
    const onChange = vi.fn();
    render(<Pager offset={20} limit={50} total={200} onChange={onChange} />);
    fireEvent.click(go("Previous page"));
    expect(onChange).toHaveBeenCalledWith(0);
  });
});

describe("ConfirmDialog", () => {
  function renderDialog(busy = false) {
    const onConfirm = vi.fn();
    const onCancel = vi.fn();
    render(
      <ConfirmDialog
        title="Set the load to 300.0 MW"
        confirmLabel="Set 300.0 MW"
        busy={busy}
        onConfirm={onConfirm}
        onCancel={onCancel}
      >
        <p>The demand is 250.0 MW now.</p>
      </ConfirmDialog>,
    );
    return { onConfirm, onCancel };
  }
  const confirm = () => screen.getByRole<HTMLButtonElement>("button", { name: "Set 300.0 MW" });

  it("says what will change and focuses the confirmation", () => {
    renderDialog();
    expect(screen.getByRole("dialog", { name: "Set the load to 300.0 MW" }).textContent).toContain(
      "The demand is 250.0 MW now.",
    );
    expect(document.activeElement).toBe(confirm());
  });

  it("confirms only on the confirmation button", async () => {
    const { onConfirm, onCancel } = renderDialog();
    await userEvent.click(confirm());
    expect(onConfirm).toHaveBeenCalledTimes(1);
    expect(onCancel).not.toHaveBeenCalled();
  });

  it("cancels on the cancel button and on Escape", async () => {
    const { onConfirm, onCancel } = renderDialog();
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await userEvent.keyboard("{Escape}");
    expect(onCancel).toHaveBeenCalledTimes(2);
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it("cancels on a click beside the dialog, not inside it", async () => {
    const { onCancel } = renderDialog();
    await userEvent.click(screen.getByRole("heading"));
    expect(onCancel).not.toHaveBeenCalled();
    // The browser reports a click on the backdrop as one on the dialog itself.
    await userEvent.click(screen.getByRole("dialog"));
    expect(onCancel).toHaveBeenCalledTimes(1);
  });

  it("can neither be dismissed nor confirmed twice while the command is on its way", async () => {
    const { onCancel } = renderDialog(true);
    await userEvent.keyboard("{Escape}");
    await userEvent.click(screen.getByRole("dialog"));
    expect(onCancel).not.toHaveBeenCalled();
    expect(confirm().disabled).toBe(true);
  });
});

describe("TitledLayer", () => {
  it("is named by its title and closes from its bar", async () => {
    const onClose = vi.fn();
    render(
      <TitledLayer title="Settings" subtitle="Kept in this browser." onClose={onClose}>
        body
      </TitledLayer>,
    );
    const layer = screen.getByRole("dialog", { name: "Settings" });
    await userEvent.click(within(layer).getByRole("button", { name: "Close" }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
