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
  // Smart Manufacturing
  ambient_temp_c: {
    title: "Factory Room Temp",
    meaning: "Outside workshop temperature (cannot be tuned on the machine).",
  },
  maintenance_skipped: {
    title: "Skipped Lubrication",
    meaning: "Maintenance step missed during shift handover.",
  },
  coolant_pressure_bar: {
    title: "Coolant Pressure",
    meaning: "Cooling fluid pressure keeping internal bearings safe.",
  },
  spindle_rpm: {
    title: "Machine Speed (RPM)",
    meaning: "How fast the spindle spins while cutting.",
  },
  bearing_friction: {
    title: "Internal Friction",
    meaning: "Wear and drag inside the machine bearings.",
  },
  machine_temp_c: {
    title: "Machine Temperature",
    meaning: "Heat built up inside the machine (spikes before breakdown).",
  },
  housing_fan_power: {
    title: "Outer Fan Speed",
    meaning: "Side-effect only — blows air outside, does not fix bearing friction.",
  },
  vibration_alarm_score: {
    title: "Vibration Alert",
    meaning: "Side-effect only — warning sensor reacting to heat & speed.",
  },
  // E-Commerce Ops
  visitor_traffic: {
    title: "Shopper Traffic",
    meaning: "Customers browsing and checking out right now.",
  },
  promo_discount_bug: {
    title: "Promo Update (v3.1)",
    meaning: "Buggy discount code update adding slow database checks.",
  },
  db_read_replicas: {
    title: "Checkout DB Servers",
    meaning: "Number of database copies handling checkout requests.",
  },
  payment_gateway_timeout_ms: {
    title: "Payment Wait Limit",
    meaning: "How long checkout waits before timing out a payment.",
  },
  checkout_latency_ms: {
    title: "Checkout Wait Time",
    meaning: "How long customers wait after clicking Pay.",
  },
  support_ticket_volume: {
    title: "Support Tickets",
    meaning: "Side-effect only — customers messaging support after slow checkout.",
  },
  cart_abandonment_pct: {
    title: "Cart Abandonment",
    meaning: "Side-effect only — shoppers leaving when checkout feels slow.",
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
  if (unit === "req/m") return `${Math.round(val)} /m`;
  if (unit === "RPM") return `${Math.round(val)} RPM`;
  if (unit === "°C") return `${val.toFixed(1)}°C`;
  if (unit === "nodes") return `${val.toFixed(1)} nodes`;
  if (unit === "%") return `${val.toFixed(0)}%`;
  return `${val.toFixed(1)}${unit ? ` ${unit}` : ""}`;
}
