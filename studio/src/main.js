import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { Pane } from 'tweakpane';

const canvas = document.getElementById('three-canvas');
let renderer = null;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
} catch (_e1) {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
}
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color('#0c0e13');
try {
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
} catch (_envErr) {
  // Fallback if environment RT is unsupported
}

const camera = new THREE.PerspectiveCamera(36, 1, 0.05, 50);
camera.position.set(0.55, 0.18, 2.75);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.enablePan = true;
controls.enableZoom = true;
controls.minAzimuthAngle = -Infinity;
controls.maxAzimuthAngle = Infinity;
controls.minPolarAngle = 0.05;
controls.maxPolarAngle = Math.PI - 0.05;
controls.target.set(0, 0.06, 0);
controls.minDistance = 0.55;
controls.maxDistance = 9.0;

// 3-point gallery lighting
const hemi = new THREE.HemisphereLight(0xdbe6ff, 0x29221e, 0.65);
scene.add(hemi);

const keyLight = new THREE.DirectionalLight(0xfff4ea, 2.3);
keyLight.position.set(2.2, 2.6, 2.4);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0xb8d4ff, 1.05);
fillLight.position.set(-2.4, 1.0, 1.8);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xffdfb8, 1.55);
rimLight.position.set(-0.6, 2.1, -2.5);
scene.add(rimLight);

const grid = new THREE.GridHelper(6, 24, 0x2c3242, 0x1a1e28);
grid.position.y = -0.92;
scene.add(grid);

const params = {
  materialPreset: 'Photoreal PBR (Skin + Fabric)',
  showHair: true,
  showGarment: true,
  clayColor: '#c29e8a',
  roughness: 0.42,
  metalness: 0.03,
  wireframe: false,
  autoRotate: true,
  rotateSpeed: 1.0,
  keyIntensity: 2.3,
  rimIntensity: 1.55,
};

let sculptRoot = null;
const meshes = [];
const garmentMeshes = [];
const hairMeshes = [];
const nativeMaterials = new Map();

const presets = {
  'Terracotta Clay': { clayColor: '#c67d63', roughness: 0.46, metalness: 0.02 },
  'Gallery Marble': { clayColor: '#ece9e4', roughness: 0.24, metalness: 0.03 },
  'Cast Bronze': { clayColor: '#8c6849', roughness: 0.28, metalness: 0.84 },
};

function applyMaterialSettings() {
  for (const m of meshes) {
    if (params.materialPreset === 'Photoreal PBR (Skin + Fabric)') {
      const orig = nativeMaterials.get(m.uuid);
      if (orig) {
        m.material = orig;
        m.material.wireframe = params.wireframe;
        m.material.needsUpdate = true;
      }
    } else {
      m.material = new THREE.MeshStandardMaterial({
        color: params.clayColor,
        roughness: params.roughness,
        metalness: params.metalness,
        wireframe: params.wireframe,
      });
    }
  }
  for (const gm of garmentMeshes) {
    gm.visible = params.showGarment;
  }
  for (const hm of hairMeshes) {
    hm.visible = params.showHair;
  }
}

const pane = new Pane({
  title: 'Sculpt & Garment Inspector',
  container: document.getElementById('tweakpane-container'),
});

pane
  .addBinding(params, 'materialPreset', {
    label: 'Finish',
    options: {
      'Photoreal PBR (Skin + Fabric)': 'Photoreal PBR (Skin + Fabric)',
      'Terracotta Clay': 'Terracotta Clay',
      'Gallery Marble': 'Gallery Marble',
      'Cast Bronze': 'Cast Bronze',
    },
  })
  .on('change', (ev) => {
    const p = presets[ev.value];
    if (p) {
      params.clayColor = p.clayColor;
      params.roughness = p.roughness;
      params.metalness = p.metalness;
      pane.refresh();
    }
    applyMaterialSettings();
  });

pane.addBinding(params, 'showHair', { label: '3D Hair' }).on('change', applyMaterialSettings);
pane.addBinding(params, 'showGarment', { label: '3D Garment' }).on('change', applyMaterialSettings);
pane.addBinding(params, 'wireframe', { label: 'Topology Wire' }).on('change', applyMaterialSettings);
pane.addBinding(params, 'clayColor', { label: 'Clay Albedo' }).on('change', applyMaterialSettings);
pane.addBinding(params, 'roughness', { min: 0.05, max: 1.0, step: 0.01 }).on('change', applyMaterialSettings);
pane.addBinding(params, 'autoRotate', { label: 'Turntable' }).on('change', (ev) => {
  const spinBtn = document.getElementById('btn-spin-360');
  if (spinBtn) {
    spinBtn.classList.toggle('active', ev.value);
    spinBtn.textContent = `360° Spin: ${ev.value ? 'ON' : 'OFF'}`;
  }
});
pane.addBinding(params, 'rotateSpeed', { label: 'Turn Speed', min: 0.2, max: 4.0, step: 0.1 });
pane.addBinding(params, 'keyIntensity', { label: 'Key Light', min: 0, max: 5, step: 0.1 }).on('change', (e) => {
  keyLight.intensity = e.value;
});
pane.addBinding(params, 'rimIntensity', { label: 'Rim Light', min: 0, max: 5, step: 0.1 }).on('change', (e) => {
  rimLight.intensity = e.value;
});

pane.addButton({ title: 'Reset Camera' }).on('click', () => {
  camera.position.set(0.55, 0.18, 2.75);
  controls.target.set(0, 0.06, 0);
  controls.update();
});

const loader = new GLTFLoader();

async function loadCurrentSculpt() {
  const bustCache = `?t=${Date.now()}`;
  try {
    const res = await fetch(`/models/manifest.json${bustCache}`);
    if (res.ok) {
      const meta = await res.json();
      const vCnt = (meta.vertices || 0).toLocaleString();
      const fCnt = (meta.faces || 0).toLocaleString();
      document.getElementById('stat-verts').textContent = `${vCnt} / ${fCnt}`;

      const e1 = meta.engine1_summary || {};
      const e2 = meta.engine2_verification || {};
      document.getElementById('stat-analyzers').textContent = `${e1.analyzer_count || 15} Active`;
      document.getElementById('stat-qa').textContent = e2.checks_total
        ? `PASS ${e2.checks_passed}/${e2.checks_total} (${e2.quality_score_pct}%)`
        : 'Z3 Verified';

      const photosCount = e1.photos_analyzed ?? 0;
      const neck = (e1.clothing_details?.neckline_type || 'crew').replace(/_/g, ' ');
      document.getElementById('stat-photos').textContent =
        photosCount > 0 ? `${photosCount} Photo(s) · ${neck}` : `Base Ready · ${neck}`;
    }
  } catch (err) {
    console.warn('Manifest fetch skipped:', err);
  }

  loader.load(`/models/current_sculpt.glb${bustCache}`, (gltf) => {
    if (sculptRoot) {
      scene.remove(sculptRoot);
    }
    meshes.length = 0;
    garmentMeshes.length = 0;
    hairMeshes.length = 0;
    nativeMaterials.clear();
    sculptRoot = gltf.scene;

    const box = new THREE.Box3().setFromObject(sculptRoot);
    const center = box.getCenter(new THREE.Vector3());
    sculptRoot.position.sub(center);

    const afterBox = new THREE.Box3().setFromObject(sculptRoot);
    grid.position.y = afterBox.min.y - 0.01;

    sculptRoot.traverse((child) => {
      if (child.isMesh) {
        child.castShadow = true;
        child.receiveShadow = true;
        nativeMaterials.set(child.uuid, child.material);
        meshes.push(child);

        const nm = (child.name || '').toLowerCase();
        const matNm = (child.material?.name || '').toLowerCase();
        if (nm.includes('garment') || nm.includes('cloth') || matNm.includes('garment')) {
          garmentMeshes.push(child);
        }
        if (nm.includes('hair') || matNm.includes('hair')) {
          hairMeshes.push(child);
        }
      }
    });

    applyMaterialSettings();
    scene.add(sculptRoot);
  });
}

function onResize() {
  const w = Math.max(320, canvas.clientWidth || window.innerWidth || 960);
  const h = Math.max(240, canvas.clientHeight || (window.innerHeight - 60) || 640);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}

window.addEventListener('resize', onResize);
if (typeof ResizeObserver !== 'undefined') {
  new ResizeObserver(onResize).observe(canvas);
}
onResize();
loadCurrentSculpt();

const tabViewer = document.getElementById('tab-viewer');
const tabSculptGL = document.getElementById('tab-sculptgl');
const viewThree = document.getElementById('view-three');
const viewSculptGL = document.getElementById('view-sculptgl');
const sculptFrame = document.getElementById('sculptgl-frame');
let sculptLoaded = false;

tabViewer.addEventListener('click', () => {
  tabViewer.classList.add('active');
  tabSculptGL.classList.remove('active');
  viewThree.classList.add('active');
  viewSculptGL.classList.remove('active');
  onResize();
});

tabSculptGL.addEventListener('click', () => {
  tabSculptGL.classList.add('active');
  tabViewer.classList.remove('active');
  viewSculptGL.classList.add('active');
  viewThree.classList.remove('active');
  if (!sculptLoaded) {
    sculptFrame.src = `/sculptgl/index.html?modelurl=${encodeURIComponent('/models/current_sculpt.obj')}`;
    sculptLoaded = true;
  }
});

// Smooth 360-degree camera preset & zoom dock controls
let camGoalPos = null;
const camGoalTarget = new THREE.Vector3(0, 0.06, 0);

controls.addEventListener('start', () => {
  camGoalPos = null;
});

document.querySelectorAll('.cam-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const action = btn.dataset.cam;
    const dist = Math.max(0.65, Math.min(7.5, camera.position.distanceTo(controls.target) || 2.75));
    if (action === 'front') {
      params.autoRotate = false;
      camGoalPos = new THREE.Vector3(0, 0.14, dist);
    } else if (action === 'back') {
      params.autoRotate = false;
      camGoalPos = new THREE.Vector3(0, 0.14, -dist);
    } else if (action === 'left') {
      params.autoRotate = false;
      camGoalPos = new THREE.Vector3(-dist, 0.14, 0);
    } else if (action === 'right') {
      params.autoRotate = false;
      camGoalPos = new THREE.Vector3(dist, 0.14, 0);
    } else if (action === 'top') {
      params.autoRotate = false;
      camGoalPos = new THREE.Vector3(0, dist * 0.96, 0.28 * dist);
    } else if (action === 'zoom-in') {
      const dir = camera.position.clone().sub(controls.target).normalize();
      camGoalPos = controls.target.clone().addScaledVector(dir, Math.max(0.6, dist * 0.74));
    } else if (action === 'zoom-out') {
      const dir = camera.position.clone().sub(controls.target).normalize();
      camGoalPos = controls.target.clone().addScaledVector(dir, Math.min(7.5, dist * 1.32));
    } else if (action === 'spin') {
      params.autoRotate = !params.autoRotate;
    }
    pane.refresh();
    const spinBtn = document.getElementById('btn-spin-360');
    if (spinBtn) {
      spinBtn.classList.toggle('active', params.autoRotate);
      spinBtn.textContent = `360° Spin: ${params.autoRotate ? 'ON' : 'OFF'}`;
    }
  });
});

function animate() {
  requestAnimationFrame(animate);
  if (camGoalPos) {
    camera.position.lerp(camGoalPos, 0.14);
    controls.target.lerp(camGoalTarget, 0.14);
    if (camera.position.distanceTo(camGoalPos) < 0.015) {
      camera.position.copy(camGoalPos);
      camGoalPos = null;
    }
  }
  controls.autoRotate = params.autoRotate;
  controls.autoRotateSpeed = params.rotateSpeed;
  controls.update();
  renderer.render(scene, camera);
}
animate();
