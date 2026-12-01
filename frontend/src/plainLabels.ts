export interface FriendlyInfo {
  title: string;
  meaning: string;
}

const FRIENDLY_MAP: Record<string, FriendlyInfo> = {
  traffic_rps: {
    title: "Website Visitors",
    meaning: "People using the app right now (external demand).",
  },
  deploy_bad_release: {
    title: "App Update v2.4",
    meaning: "Recent software update that caused extra database work.",
  },
  db_pool_capacity: {
    title: "Database Capacity",
    meaning: "How many database requests can run at the same time.",
  },
  cache_ttl_sec: {
    title: "Fast-Memory Timer",
    meaning: "How long common answers stay saved in fast memory.",
  },
  rate_limit_cap: {
    title: "Visitor Speed Limit",
    meaning: "Cap on incoming requests per second to prevent overload.",
  },
  cache_hit_rate: {
    title: "Fast-Memory Hits",
    meaning: "Requests answered instantly without bothering the database.",
  },
  db_pool_saturation: {
    title: "Database Workload",
    meaning: "How full and backed-up the database currently is.",
  },
  api_p99_latency_ms: {
    title: "Page Load Delay",
    meaning: "How long users wait for pages or buttons to respond.",
  },
  cpu_utilization: {
    title: "Server CPU Usage",
    meaning: "Side-effect only — rises when traffic is high or pages wait.",
  },
  retry_storm_rate: {
    title: "Repeat Retries",
    meaning: "Side-effect only — apps/users clicking refresh when slow.",
  },
  failure_probability: {
    title: "Crash Risk",
    meaning: "Probability that user requests fail with errors.",
  },
};

export function friendlyName(id: string, fallback: string): string {
  return FRIENDLY_MAP[id]?.title ?? fallback;
}

export function friendlyMeaning(id: string): string {
  return FRIENDLY_MAP[id]?.meaning ?? "Observed variable from dataset.";
}

export function formatMetric(val: number, unit: string): string {
  if (unit === "prob") return `${(val * 100).toFixed(0)}%`;
  if (unit === "flag") return val >= 0.5 ? "Active" : "Off";
  if (unit === "ms") return `${Math.round(val)} ms`;
  if (unit === "req/s") return `${Math.round(val)} /s`;
  if (unit === "%") return `${val.toFixed(0)}%`;
  return `${val.toFixed(1)}${unit ? ` ${unit}` : ""}`;
}
