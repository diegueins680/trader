// Scheduled and manual cycles can share a SHA. Neither the current cycle
// nor an earlier planner failure is a downstream check of the code.
export function downstreamWorkflowRuns(runs) {
  if (!Array.isArray(runs)) return [];
  return runs.filter((run) => run.path !== ".github/workflows/autoloop.yml");
}
