// A cycle builds, tests and writes its status in the runner's checkout. Starting one on a
// nearly full volume fails part-way and can take the supervisor down with it, so the
// runner waits instead. Returns the reason to wait, or null when there is room or the
// reserve is switched off (0).
export function describeDiskReserveShortage({ availableBytes, minFreeMb } = {}) {
  const reserveMb = Number(minFreeMb);
  if (!Number.isFinite(reserveMb) || reserveMb <= 0) return null;
  const available = Number(availableBytes);
  if (!Number.isFinite(available) || available < 0) return null;
  const availableMb = Math.floor(available / (1024 * 1024));
  if (availableMb >= reserveMb) return null;
  return `only ${availableMb} MB of disk space is free (minimum ${Math.floor(reserveMb)} MB); free space before more bounded cycles run`;
}
