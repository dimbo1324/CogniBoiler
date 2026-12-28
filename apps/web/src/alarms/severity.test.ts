import { describe, expect, it } from "vitest";

import { CriticalIcon, WarningIcon } from "@/ui/icons";
import { isCritical, severityGlyph, severityOf, severityTone } from "./severity";

describe("severity", () => {
  it("knows one word and treats everything else as a warning", () => {
    expect(isCritical("critical")).toBe(true);
    expect(isCritical("CRITICAL")).toBe(false);
    expect(severityOf("critical")).toBe("critical");
    expect(severityOf("warning")).toBe("warning");
    expect(severityOf("whatever the backend adds next")).toBe("warning");
  });

  it("draws critical and warning differently", () => {
    expect(severityGlyph("critical")).toBe(CriticalIcon);
    expect(severityGlyph("warning")).toBe(WarningIcon);
    expect(severityTone("critical")).toBe("crit");
    expect(severityTone("warning")).toBe("warn");
  });
});
