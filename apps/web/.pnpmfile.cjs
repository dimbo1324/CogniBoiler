// Corrections to what packages say about themselves, applied while pnpm resolves them.
//
// openapi-typescript drives the TypeScript compiler from JavaScript, which the native
// TypeScript 7 no longer offers. It asks for "some TypeScript of the project" and would get
// that one, so it is given the last version with the JavaScript API, to itself.
const COMPILER_WITH_JS_API = "6.0.3";

function readPackage(manifest) {
  if (manifest.name === "openapi-typescript") {
    delete manifest.peerDependencies.typescript;
    manifest.dependencies.typescript = COMPILER_WITH_JS_API;
  }
  return manifest;
}

module.exports = { hooks: { readPackage } };
