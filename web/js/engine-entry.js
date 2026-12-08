// Classic (non-module) worker entry for the song engine.
//
// LiteRT.js loads its Emscripten glue with importScripts(), which module workers forbid, so the
// engine is a module imported from this classic worker. Emscripten also starts its WASM thread
// workers from the *current* worker's URL, i.e. this file; those are named "em-pthread", and
// for them this file just loads the threaded glue (served same-origin by sw.js).
if (self.name === "em-pthread") {
  importScripts(new URL("../vendor/litert/litert_wasm_threaded_internal.js", self.location.href).href);
} else {
  import("./engine.worker.js").catch((e) => self.postMessage({ type: "error", message: `engine failed to load: ${e.message}` }));
}
