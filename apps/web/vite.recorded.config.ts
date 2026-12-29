// The build of the recorded demo: the same console with recordings instead of a gateway, as
// plain files that any web server can hand out (GitHub Pages does).

import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

import { alias, plugins, splitLibraries } from "./vite.shared.ts";

const here = (path: string) => fileURLToPath(new URL(path, import.meta.url));

export default defineConfig({
  root: here("recorded"),
  // Relative addresses: the demo may lie in a folder of a site.
  base: "./",
  publicDir: false,
  plugins: plugins(),
  resolve: { alias },
  build: {
    outDir: here("dist-recorded"),
    emptyOutDir: true,
    assetsInlineLimit: 0,
    rolldownOptions: splitLibraries,
  },
  server: {
    host: "127.0.0.1",
    port: 5174,
    strictPort: true,
    // The page lies in a folder of its own; the console it starts does not.
    fs: { allow: [here(".")] },
  },
  preview: { host: "127.0.0.1", port: 4174, strictPort: true },
});
