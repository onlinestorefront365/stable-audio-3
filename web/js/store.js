// Song library in IndexedDB (no server, no database): one record per song, audio as a Blob,
// plus the latents and prompt encoding so a song can be extended later.
const DB = "sa3-studio", STORE = "songs", VERSION = 1;
let dbp = null;

function db() {
  dbp ??= new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, VERSION);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: "id" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return dbp;
}

async function tx(mode, fn) {
  const d = await db();
  return new Promise((resolve, reject) => {
    const t = d.transaction(STORE, mode);
    const out = fn(t.objectStore(STORE));
    t.oncomplete = () => resolve(out?.result ?? out);
    t.onerror = () => reject(t.error);
    t.onabort = () => reject(t.error);
  });
}

export const songs = {
  all: async () => {
    const list = await tx("readonly", (s) => s.getAll());
    return list.sort((a, b) => b.createdAt - a.createdAt);
  },
  get: (id) => tx("readonly", (s) => s.get(id)),
  put: (song) => tx("readwrite", (s) => s.put(song)),
  delete: (id) => tx("readwrite", (s) => s.delete(id)),
  clear: () => tx("readwrite", (s) => s.clear()),
};
