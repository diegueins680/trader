// Scheduled and manual cycles can share a SHA. Neither the current cycle
// nor an earlier planner failure is a downstream check of the code.
export function downstreamWorkflowRuns(runs) {
  if (!Array.isArray(runs)) return [];
  return runs.filter((run) => run.path !== ".github/workflows/autoloop.yml");
}

// A workflow model override must reach the matching provider when both
// keys are installed. Explicit backend choices still take precedence.
export function backendForModel(backend, model, hasBothKeys) {
  if (!hasBothKeys) return backend;
  if ((backend.trim().toLowerCase() || "auto") !== "auto") return backend;
  if (/^gpt-/i.test(model)) return "openai";
  if (/^claude-/i.test(model)) return "anthropic";
  return backend;
}
