// Register sw.js and reload once so the page runs cross-origin isolated (see sw.js).
// Resolves true when isolated, false when that isn't possible (service workers blocked or
// unsupported); generation then runs single-threaded, about 3.5x slower. Never throws.
export async function ensureIsolation(swUrl) {
  if (self.crossOriginIsolated) return true;
  if (!("serviceWorker" in navigator) || !window.isSecureContext) return false;
  try {
    await navigator.serviceWorker.register(swUrl);
    // `ready` never settles if the worker can't activate (e.g. blocked by policy)
    await Promise.race([navigator.serviceWorker.ready, new Promise((_, no) => setTimeout(() => no(new Error("timeout")), 8000))]);
  } catch {
    return false;
  }
  const key = "sa3-coi-reload";
  if (!sessionStorage.getItem(key)) {
    sessionStorage.setItem(key, "1");
    location.reload();
    await new Promise(() => {}); // wait for the reload
  }
  sessionStorage.removeItem(key);
  return self.crossOriginIsolated;
}
