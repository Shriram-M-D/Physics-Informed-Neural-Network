import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, ThreeEvent } from "@react-three/fiber";
import { OrbitControls, Html } from "@react-three/drei";
import * as THREE from "three";
import { useStore } from "../store";
import { depthColor, anomColor } from "../lib/colors";

interface GridStation {
  id: string; lat: number; lon: number; name: string; district: string;
  aquifer: string; split: string; sen: number | null; dtw: (number | null)[]; dh: (number | null)[];
}

const LON0 = 76.2, LAT0 = 15.1, SCALE = 62;
const proj = (lon: number, lat: number): [number, number] => {
  const x = (lon - LON0) * Math.cos((LAT0 * Math.PI) / 180) * SCALE;
  const z = -(lat - LAT0) * SCALE;
  return [x, z];
};

function Boundary({ data }: { data: any }) {
  const points = useMemo(() => {
    const segs: [number, number, number][][] = [];
    const g = data?.features?.[0]?.geometry;
    if (!g) return segs;
    const rings: number[][][] =
      g.type === "Polygon" ? g.coordinates : g.type === "MultiPolygon" ? g.coordinates.flat() : [];
    for (const ring of rings) {
      const line: [number, number, number][] = ring.map(([lon, lat]) => {
        const [x, z] = proj(lon, lat);
        return [x, 0.15, z];
      });
      segs.push(line);
    }
    return segs;
  }, [data]);

  return (
    <group>
      {points.map((line, i) => (
        <line key={i}>
          <bufferGeometry>
            <bufferAttribute
              attach="attributes-position"
              args={[new Float32Array(line.flat()), 3]}
            />
          </bufferGeometry>
          <lineBasicMaterial color="#2dd4bf" transparent opacity={0.75} />
        </line>
      ))}
    </group>
  );
}

function Bars({ stations, qi, colorBy, onHover, onSelect }: {
  stations: GridStation[]; qi: number; colorBy: string;
  onHover: (s: GridStation | null, p?: [number, number, number]) => void;
  onSelect: (s: GridStation) => void;
}) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const [hovered, setHovered] = useState<number | null>(null);

  const valid = useMemo(() => stations.filter((s) => s.dtw[qi] != null), [stations, qi]);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    for (let i = 0; i < valid.length; i++) {
      const s = valid[i];
      const depth = s.dtw[qi] as number;
      const h = Math.max(0.25, Math.min(38, depth)) * 0.32;
      const [x, z] = proj(s.lon, s.lat);
      dummy.position.set(x, h / 2, z);
      dummy.scale.set(0.5, h, 0.5);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      const dh = s.dh[qi];
      if (colorBy === "anomaly" && dh != null) col.set(anomColor(dh, -8, 8));
      else if (colorBy === "trend" && s.sen != null) col.set(anomColor(s.sen, -1.5, 1.5));
      else col.set(depthColor(depth, 0, 32));
      mesh.setColorAt(i, col);
    }
    mesh.count = valid.length;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [valid, qi, colorBy]);

  return (
    <instancedMesh
      ref={meshRef}
      args={[undefined as any, undefined as any, valid.length || 1]}
      onPointerMove={(e: ThreeEvent<PointerEvent>) => {
        e.stopPropagation();
        if (e.instanceId != null) {
          setHovered(e.instanceId);
          const s = valid[e.instanceId];
          const depth = (s.dtw[qi] as number) * 0.32;
          const [x, z] = proj(s.lon, s.lat);
          onHover(s, [x, depth + 1.5, z]);
        }
      }}
      onPointerOut={() => { setHovered(null); onHover(null); }}
      onClick={(e: ThreeEvent<MouseEvent>) => {
        e.stopPropagation();
        if (e.instanceId != null) onSelect(valid[e.instanceId]);
      }}
    >
      <boxGeometry args={[1, 1, 1]} />
      <meshStandardMaterial vertexColors roughness={0.6} metalness={0.1} />
    </instancedMesh>
  );
}

function Ground() {
  return (
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.02, 0]} receiveShadow>
      <planeGeometry args={[220, 220]} />
      <meshStandardMaterial color="#0b1220" transparent opacity={0.85} />
    </mesh>
  );
}

function Rig() {
  useFrame((state) => {
    // subtle idle parallax disabled for stability
    void state;
  });
  return null;
}

export default function Scene3D() {
  const [grid, setGrid] = useState<{ months: string[]; stations: GridStation[] } | null>(null);
  const [geo, setGeo] = useState<any>(null);
  const [qi, setQi] = useState(0);
  const [hover, setHover] = useState<{ s: GridStation; p: [number, number, number] } | null>(null);
  const { colorBy, setStation } = useStore();

  useEffect(() => {
    fetch("/api/station_grid").then((r) => r.json()).then((g) => {
      setGrid(g);
      const cands = g.months.map((m: string, i: number) => (m.slice(5) === "11" ? i : -1)).filter((i: number) => i >= 0);
      setQi(cands.length ? cands[cands.length - 1] : g.months.length - 1);
    });
    fetch("/api/geo/karnataka").then((r) => r.json()).then(setGeo);
  }, []);

  const stations = useMemo(() => {
    if (!grid) return [];
    return grid.stations.filter((s) => s.split !== "val");
  }, [grid]);

  return (
    <div className="relative h-full w-full overflow-hidden rounded-xl border border-line bg-[#060a10]">
      <Canvas camera={{ position: [4, 62, 78], fov: 42 }} dpr={[1, 2]}>
        <ambientLight intensity={0.7} />
        <directionalLight position={[40, 80, 30]} intensity={1.1} />
        <directionalLight position={[-40, 40, -30]} intensity={0.4} color="#38bdf8" />
        <Ground />
        {geo && <Boundary data={geo} />}
        {grid && (
          <Bars
            stations={stations}
            qi={qi}
            colorBy={colorBy}
            onHover={(s, p) => setHover(s && p ? { s, p } : null)}
            onSelect={(s) => setStation(s.id)}
          />
        )}
        {hover && (
          <Html position={hover.p} center distanceFactor={60} zIndexRange={[20, 0]}>
            <div className="panel whitespace-nowrap px-2.5 py-1.5 text-[11px]">
              <div className="font-semibold text-ink">{hover.s.name}</div>
              <div className="text-muted">{hover.s.district} · {hover.s.aquifer}</div>
              <div className="mt-1 text-ink">Depth <b>{hover.s.dtw[qi] ?? "—"} m</b></div>
            </div>
          </Html>
        )}
        <OrbitControls enablePan minDistance={30} maxDistance={180} maxPolarAngle={Math.PI / 2.15} />
        <Rig />
      </Canvas>

      {grid && (
        <div className="absolute bottom-3 left-3 right-3 z-10 panel flex items-center gap-3 px-3 py-2">
          <span className="mono text-[11px] text-ink w-24">{grid.months[qi]}</span>
          <input type="range" min={0} max={grid.months.length - 1} value={qi}
            onChange={(e) => setQi(parseInt(e.target.value))}
            className="h-1 flex-1 cursor-pointer appearance-none rounded bg-line accent-accent" />
          <span className="text-[10px] text-muted">{stations.length} bars · drag to orbit</span>
        </div>
      )}

      <div className="absolute left-3 top-3 z-10 panel px-3 py-2 text-[11px] text-muted">
        <span className="text-ink font-medium">3D depth field</span> · bar height = depth to water
      </div>
    </div>
  );
}
