const artifacts = [
  {
    id: "alexander",
    name: "Alexander Đại đế",
    material: "Đá cẩm thạch",
    description: "Đầu tượng chân dung bằng đá cẩm thạch. Phần sau đầu từng được tạo hình để gắn phần tóc làm từ vật liệu khác.",
    source: "https://github.com/BritishMuseumDH/alexanderTheGreat",
  },
  {
    id: "vespasian",
    name: "Hoàng đế Vespasian",
    material: "Đá cẩm thạch",
    description: "Đầu tượng Hoàng đế La Mã Vespasian, từng thuộc một bức tượng lớn hơn người thật. Một giả thuyết cho rằng tác phẩm được tạc lại từ chân dung Nero.",
    source: "https://github.com/BritishMuseumDH/vespasian",
  },
  {
    id: "amaravati",
    name: "Sư tử đá Amaravati",
    material: "Đá vôi",
    description: "Tượng sư tử canh giữ từ tháp Amaravati, có niên đại thế kỷ II TCN. Tượng từng được đặt trên lan can gần một lối vào.",
    source: "https://github.com/BritishMuseumDH/amaravatiGuardianLion",
  },
  {
    id: "ramesses",
    name: "Tượng Ramesses IV",
    material: "Đá greywacke",
    description: "Tượng pharaoh Ramesses IV quỳ dâng lễ vật. Phần đầu gối, hai tay và hai bình lễ được phục dựng về sau.",
    source: "https://github.com/BritishMuseumDH/ramesesIV",
  },
  {
    id: "amun",
    name: "Cừu thần Amun",
    material: "Đá granite",
    description: "Thần Amun hiện thân thành cừu đực. Tượng nhỏ của vua Taharqa nằm giữa hai chân trước, dưới đầu cừu.",
    source: "https://github.com/BritishMuseumDH/amunRam",
  },
  {
    id: "virgin",
    name: "Đức Mẹ và Hài Nhi",
    material: "Đá alabaster",
    description: "Tượng thời Trung cổ khắc Đức Mẹ đội vương miện và bế Hài Nhi. Xoay tượng để xem nếp áo, phần lưng và bệ tượng.",
    source: "https://github.com/BritishMuseumDH/virginAndChild",
  },
  {
    id: "boat",
    name: "Thuyền Ai Cập cổ",
    material: "Gỗ",
    description: "Mô hình thuyền tang lễ bằng gỗ từ Vương triều thứ 12 của Ai Cập. Trên thân thuyền dài 77,5 cm có mái che, các tượng nhỏ và mái chèo. Bạn có thể xoay khoảng 286° theo phạm vi ảnh chụp.",
    source: "https://github.com/BritishMuseumDH/egyptianBoat",
  },
];

const find = (id) => document.getElementById(id);
const list = find("artifact-list");
find("artifact-count").textContent = `${artifacts.length} hiện vật`;
const sourceList = find("source-list");
const credits = find("nguon").querySelector("details");
const stage = find("stage");
const picture = find("artifact-image");
const notice = find("viewer-notice");
const slider = find("angle");
const value = find("angle-value");
const left = find("turn-left");
const right = find("turn-right");
const reset = find("reset");
const manifestCache = new Map();
const frameCache = new Map();
let selection;
let orbit;
let frameIndex = 0;
let renderRequest = 0;
let drag;

function asset(id, name) {
  return `./assets/${id}/${name}`;
}

const choices = artifacts.map((artifact) => {
  const option = document.createElement("button");
  option.type = "button";
  option.className = "artifact-option";
  option.setAttribute("aria-pressed", "false");
  const thumb = new Image(45, 45);
  thumb.className = "option-thumb";
  thumb.alt = "";
  thumb.src = asset(artifact.id, "thumbnail.webp");
  const label = document.createElement("span");
  const name = document.createElement("span");
  name.className = "option-name";
  name.textContent = artifact.name;
  const material = document.createElement("span");
  material.className = "option-material";
  material.textContent = artifact.material;
  label.append(name, material);
  option.append(thumb, label);
  option.addEventListener("click", () => select(artifact.id, true));
  list.append(option);

  const source = document.createElement("a");
  source.href = artifact.source;
  source.textContent = artifact.name;
  const item = document.createElement("li");
  item.append(source);
  sourceList.append(item);
  return option;
});

function loadOrbit(id) {
  if (!manifestCache.has(id)) {
    const request = fetch(asset(id, "orbit.json")).then(async (response) => {
      if (!response.ok) throw new Error("Camera path unavailable");
      const result = await response.json();
      if (!result.angles?.length || !Number.isInteger(result.initial) ||
          result.initial < 0 || result.initial >= result.angles.length) {
        throw new Error("Invalid camera path");
      }
      return result;
    }).catch((error) => {
      manifestCache.delete(id);
      throw error;
    });
    manifestCache.set(id, request);
  }
  return manifestCache.get(id);
}

function getFrame(id, index) {
  const path = asset(id, `frame-${String(index).padStart(3, "0")}.webp`);
  if (frameCache.has(path)) {
    const cached = frameCache.get(path);
    frameCache.delete(path);
    frameCache.set(path, cached);
    return cached;
  }

  const image = new Image();
  image.src = path;
  const decoded = image.decode().then(() => image.src).catch((error) => {
    frameCache.delete(path);
    throw error;
  });
  frameCache.set(path, decoded);
  if (frameCache.size > 22) frameCache.delete(frameCache.keys().next().value);
  return decoded;
}

function normalizeFrame(index) {
  const length = orbit.angles.length;
  return orbit.loop ? ((index % length) + length) % length : Math.max(0, Math.min(length - 1, index));
}

function showFrame(index) {
  if (!orbit) return;
  const target = normalizeFrame(index);
  const id = selection;
  const request = ++renderRequest;
  frameIndex = target;
  slider.value = String(target);
  const angle = `${orbit.angles[target]}°`;
  value.textContent = angle;
  slider.setAttribute("aria-valuetext", angle);
  left.disabled = !orbit.loop && target === 0;
  right.disabled = !orbit.loop && target === orbit.angles.length - 1;

  getFrame(id, target).then((src) => {
    if (request !== renderRequest) return;
    picture.src = src;
    notice.hidden = true;
    for (const offset of [-1, 1, -2, 2, -3, 3]) {
      const nearby = normalizeFrame(target + offset);
      if (nearby !== target) getFrame(id, nearby).catch(() => {});
    }
  }).catch(() => {
    if (request !== renderRequest) return;
    notice.textContent = "Không tải được góc nhìn này. Hãy thử xoay sang góc khác.";
    notice.hidden = false;
  });
}

async function select(id, updateHash = false) {
  const index = artifacts.findIndex((artifact) => artifact.id === id);
  const artifact = artifacts[index < 0 ? 0 : index];
  if (artifact.id === selection && orbit) return;

  selection = artifact.id;
  const request = ++renderRequest;
  orbit = null;
  drag = undefined;
  stage.classList.remove("dragging");
  if (updateHash) history.replaceState(null, "", `#${artifact.id}`);
  for (const [choiceIndex, button] of choices.entries()) {
    button.setAttribute("aria-pressed", String(artifacts[choiceIndex].id === artifact.id));
  }
  find("artifact-name").textContent = artifact.name;
  find("artifact-description").textContent = artifact.description;
  find("artifact-material").textContent = artifact.material;
  picture.alt = `Góc nhìn hiện vật ${artifact.name}`;
  picture.removeAttribute("src");
  notice.textContent = "Đang tải hiện vật…";
  notice.hidden = false;
  value.textContent = "—";
  slider.disabled = left.disabled = right.disabled = reset.disabled = true;

  try {
    const loaded = await loadOrbit(artifact.id);
    if (request !== renderRequest) return;
    orbit = loaded;
    slider.max = String(orbit.angles.length - 1);
    slider.disabled = reset.disabled = false;
    showFrame(orbit.initial);
  } catch {
    if (request !== renderRequest) return;
    notice.textContent = "Chưa tải được hiện vật. Bấm lại tên hiện vật để thử.";
  }
}

stage.addEventListener("pointerdown", (event) => {
  if (!orbit || drag || event.button !== 0) return;
  stage.setPointerCapture(event.pointerId);
  stage.classList.add("dragging");
  drag = { id: event.pointerId, x: event.clientX, index: frameIndex };
});
stage.addEventListener("pointermove", (event) => {
  if (drag?.id !== event.pointerId) return;
  const index = drag.index + Math.round((drag.x - event.clientX) / 7);
  if (normalizeFrame(index) !== frameIndex) showFrame(index);
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  stage.addEventListener(name, (event) => {
    if (drag?.id !== event.pointerId) return;
    drag = undefined;
    stage.classList.remove("dragging");
  });
}
stage.addEventListener("keydown", (event) => {
  if (!orbit || (event.key !== "ArrowLeft" && event.key !== "ArrowRight")) return;
  event.preventDefault();
  showFrame(frameIndex + (event.key === "ArrowRight" ? 1 : -1));
});

slider.addEventListener("input", () => showFrame(slider.valueAsNumber));
left.addEventListener("click", () => showFrame(frameIndex - 1));
right.addEventListener("click", () => showFrame(frameIndex + 1));
reset.addEventListener("click", () => orbit && showFrame(orbit.initial));

function applyHash() {
  const target = location.hash.slice(1);
  if (target === "nguon") {
    credits.open = true;
  }
  if (!selection || artifacts.some((artifact) => artifact.id === target)) select(target);
}
find("source-link").addEventListener("click", () => { credits.open = true; });
window.addEventListener("hashchange", applyHash);
applyHash();
