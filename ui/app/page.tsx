"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type QuoteOut = {
  bid: number;
  ask: number;
  skew: number;
  half_spread: number;
  expected_pnl: number;
  inventory_risk_score: number;
  policy_used: string;
  disclaimer: string;
};

type InvPoint = { t: number; q: number };

export default function Home() {
  const [mid, setMid] = useState(50000);
  const [spread, setSpread] = useState(5);
  const [sigma, setSigma] = useState(1.0);
  const [inventory, setInventory] = useState(0.0);
  const [policy, setPolicy] = useState<"avellaneda_stoikov" | "q_learning" | "greedy">(
    "avellaneda_stoikov"
  );
  const [result, setResult] = useState<QuoteOut | null>(null);
  const [invPath, setInvPath] = useState<InvPoint[]>([]);
  const [pnlSum, setPnlSum] = useState(0);
  const [step, setStep] = useState(0);
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true);
    const body = {
      book_snapshot: {
        mid, spread, sigma_short: sigma,
        queue_depth_bid: 1.0, queue_depth_ask: 1.0, vol_imbalance: 0.0,
      },
      inventory,
      t_remaining: 28800,
      policy,
    };
    const res = await fetch(`${API}/quote`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const j = (await res.json()) as QuoteOut;
    setResult(j);
    // Append a synthetic inventory point so the chart updates as the user clicks.
    setStep((s) => s + 1);
    setInvPath((p) => [...p, { t: p.length, q: inventory }].slice(-60));
    setPnlSum((s) => s + j.expected_pnl);
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-6xl mx-auto">
      <h1 className="text-3xl font-bold">Crypto Market-Making Sim</h1>
      <p className="opacity-70 mb-6">
        Quote both sides, manage your inventory, survive the toxic flow.
      </p>

      <section className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="rounded-2xl border p-5 md:col-span-1">
          <h2 className="text-lg font-semibold mb-4">Order book</h2>

          <Slider
            label={`Mid (USD): ${mid.toFixed(0)}`}
            value={mid}
            min={40000}
            max={70000}
            step={50}
            onChange={setMid}
          />
          <Slider
            label={`Spread (USD): ${spread.toFixed(2)}`}
            value={spread}
            min={0.5}
            max={50}
            step={0.5}
            onChange={setSpread}
          />
          <Slider
            label={`sigma_short: ${sigma.toFixed(3)}`}
            value={sigma}
            min={0.1}
            max={5.0}
            step={0.1}
            onChange={setSigma}
          />

          <h3 className="text-sm font-semibold mt-5 mb-2">Inventory</h3>
          <Slider
            label={`q (BTC): ${inventory.toFixed(3)}`}
            value={inventory}
            min={-0.25}
            max={0.25}
            step={0.005}
            onChange={setInventory}
          />

          <h3 className="text-sm font-semibold mt-5 mb-2">Policy</h3>
          <select
            value={policy}
            onChange={(e) => setPolicy(e.target.value as typeof policy)}
            className="w-full border rounded px-3 py-2"
          >
            <option value="avellaneda_stoikov">Avellaneda-Stoikov</option>
            <option value="q_learning">Tabular Q-learning</option>
            <option value="greedy">Greedy (mid +/- spread/2)</option>
          </select>

          <button
            onClick={run}
            disabled={loading}
            className="mt-5 rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50 w-full"
          >
            {loading ? "Quoting..." : "Get quote"}
          </button>
        </div>

        <div className="rounded-2xl border p-5 md:col-span-2">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-lg font-semibold">Quote suggestion</h2>
            {result && (
              <InventoryBadge score={result.inventory_risk_score} />
            )}
          </div>

          {!result && (
            <p className="opacity-60 text-sm">
              Configure the book + inventory and click Get quote.
            </p>
          )}

          {result && (
            <>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <Stat label="bid" value={result.bid.toFixed(2)} />
                <Stat label="ask" value={result.ask.toFixed(2)} />
                <Stat label="skew" value={result.skew.toFixed(3)} />
                <Stat label="half-spread" value={result.half_spread.toFixed(2)} />
                <Stat label="E[step PnL]" value={result.expected_pnl.toFixed(4)} />
                <Stat label="Cum E[PnL]" value={pnlSum.toFixed(4)} />
                <Stat label="inv risk" value={(result.inventory_risk_score * 100).toFixed(0) + "%"} />
                <Stat label="policy" value={result.policy_used} />
              </div>

              <div className="mt-6">
                <div className="text-xs uppercase opacity-60 mb-2">
                  Inventory trajectory (last 60 steps)
                </div>
                <InventoryChart points={invPath} />
              </div>

              <p className="mt-5 text-xs opacity-60 italic">{result.disclaimer}</p>
            </>
          )}
        </div>
      </section>
    </main>
  );
}

function InventoryBadge({ score }: { score: number }) {
  const safe = score < 0.5;
  return (
    <span
      className={`px-3 py-1 rounded-full text-xs font-semibold ${
        safe ? "bg-green-100 text-green-800" : score < 0.85 ? "bg-yellow-100 text-yellow-800" : "bg-red-100 text-red-800"
      }`}
    >
      inv risk: {Math.round(score * 100)}%
    </span>
  );
}

function InventoryChart({ points }: { points: InvPoint[] }) {
  if (points.length < 2) {
    return <div className="text-xs opacity-60">Quote at least twice to plot.</div>;
  }
  const w = 480;
  const h = 120;
  const min = -0.25;
  const max = 0.25;
  const stepX = w / Math.max(points.length - 1, 1);
  const path = points
    .map(
      (p, i) =>
        `${i === 0 ? "M" : "L"} ${i * stepX} ${h - ((p.q - min) / (max - min)) * h}`
    )
    .join(" ");
  // Inventory band lines
  const yBand = (q: number) => h - ((q - min) / (max - min)) * h;
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-32 border rounded">
      <line x1="0" y1={yBand(0.20)} x2={w} y2={yBand(0.20)} stroke="#dc2626" strokeDasharray="4 4" />
      <line x1="0" y1={yBand(-0.20)} x2={w} y2={yBand(-0.20)} stroke="#dc2626" strokeDasharray="4 4" />
      <line x1="0" y1={yBand(0)} x2={w} y2={yBand(0)} stroke="#9ca3af" />
      <path d={path} fill="none" stroke="#1f2937" strokeWidth="2" />
    </svg>
  );
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="mb-4">
      <div className="text-sm mb-1">{label}</div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
      />
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border p-3">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-lg font-semibold mt-1">{value}</div>
    </div>
  );
}
