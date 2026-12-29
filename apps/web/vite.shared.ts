// What the console and the recorded demo are built with alike.

import { fileURLToPath } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import type { BuildEnvironmentOptions } from "vite";

export const plugins = () => [react(), tailwindcss()];

export const alias = { "@": fileURLToPath(new URL("src", import.meta.url)) };

/**
 * Libraries change seldom: in a file of their own a browser keeps them from one version of the
 * console to the next.
 */
export const splitLibraries: BuildEnvironmentOptions["rolldownOptions"] = {
  output: { codeSplitting: { groups: [{ name: "libraries", test: /node_modules/u }] } },
};
