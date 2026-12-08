// Register sw.js and reload once so the page runs cross-origin isolated (see sw.js).
// Resolves true when isolated, false when that isn't possible (then generation runs
// single-threaded, about 3.5x slower).
export async function ensureIsolation(swUrl) {
  if (self.crossOriginIsolated) return true;
  if (!("serviceWorker" in navigator) || !window.isSecureContext) return false;
  const reg = await navigator.serviceWorker.register(swUrl);
  await navigator.serviceWorker.ready;
  const key = "sa3-coi-reload";
  if (!sessionStorage.getItem(key)) {
    sessionStorage.setItem(key, "1");
    location.reload();
    await new Promise(() => {}); // wait for the reload
  }
  sessionStorage.removeItem(key);
  return !!reg && self.crossOriginIsolated;
}
