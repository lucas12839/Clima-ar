/* ClimaAR · interfaz 24/11/2026
   Vista General: un solo pedido chico (/resumen) por minuto, y solo
   mientras la página está a la vista. El pronóstico se pide cada 30 min.
   Vista Meteorólogos: se piden los datos completos solo al abrirla. */
{
// config.js declara CLIMAAR_CONFIG con "const", que no queda en window:
// hay que preguntarlo directo (24/11/2026: la app pedía /resumen sin /api).
const API = (typeof CLIMAAR_CONFIG !== "undefined" && CLIMAAR_CONFIG.API_BASE_URL) || "/api";
const MIN_RESUMEN = 60 * 1000;
const MIN_PRONOSTICO = 30 * 60 * 1000;
const MIN_METEO = 2 * 60 * 1000;

const $ = id => document.getElementById(id);
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num = v => (v === null || v === undefined || v === "" || !isFinite(Number(v))) ? null : Number(v);
const fmt = (v, d = 0) => num(v) === null ? "—" : Number(v).toLocaleString("es-AR", { maximumFractionDigits: d, minimumFractionDigits: d });

const estado = {
  vista: "general",
  localidad: leer("climaar_localidad") || "bahia_blanca",
  resumen: null,
  pronostico: null,
  frameMostrado: null,
  tiempos: {}
};

function leer(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
function guardar(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }

async function pedir(ruta, ms = 20000) {
  const c = new AbortController();
  const t = setTimeout(() => c.abort(), ms);
  try {
    const r = await fetch(API + ruta, { cache: "no-store", signal: c.signal, headers: { Accept: "application/json" } });
    if (!r.ok) throw new Error(ruta + " " + r.status);
    return await r.json();
  } finally { clearTimeout(t); }
}

/* ---------- Textos ---------- */

const PUNTOS = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSO","SO","OSO","O","ONO","NO","NNO"];
const NOMBRE_PUNTO = { N:"norte", NNE:"norte-noreste", NE:"noreste", ENE:"este-noreste", E:"este", ESE:"este-sureste", SE:"sureste", SSE:"sur-sureste", S:"sur", SSO:"sur-suroeste", SO:"suroeste", OSO:"oeste-suroeste", O:"oeste", ONO:"oeste-noroeste", NO:"noroeste", NNO:"norte-noroeste" };
const punto = g => num(g) === null ? null : PUNTOS[Math.round(((Number(g) % 360) + 360) % 360 / 22.5) % 16];
const FENOMENOS = [["lluvia","Lluvia"],["viento","Viento"],["granizo","Granizo"],["electrica","Rayos"]];

function horaLocal(iso) {
  const d = iso ? new Date(iso) : null;
  if (!d || isNaN(d)) return "—";
  return d.toLocaleTimeString("es-AR", { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "America/Argentina/Buenos_Aires" });
}

/* Cielo: código del tiempo de Open-Meteo; si falta, la nubosidad. */
function cielo(codigo, nubes, lluvia) {
  const c = num(codigo);
  if (c !== null) {
    if (c >= 95) return ["Tormenta", "tormenta"];
    if (c >= 80) return ["Chaparrones", "lluvia"];
    if (c >= 71 && c <= 77) return ["Nieve", "lluvia"];
    if (c >= 61) return ["Lluvia", "lluvia"];
    if (c >= 51) return ["Llovizna", "lluvia"];
    if (c >= 45) return ["Niebla", "nublado"];
    if (c === 3) return ["Nublado", "nublado"];
    if (c === 2) return ["Parcialmente nublado", "parcial"];
    if (c === 1) return ["Mayormente despejado", "sol"];
    return ["Despejado", "sol"];
  }
  if (num(lluvia) > 0) return ["Lluvia", "lluvia"];
  const n = num(nubes);
  if (n === null) return ["—", "parcial"];
  if (n < 20) return ["Despejado", "sol"];
  if (n < 50) return ["Algo nublado", "parcial"];
  if (n < 85) return ["Mayormente nublado", "nublado"];
  return ["Nublado", "nublado"];
}

function esDeNoche() {
  const h = Number(new Date().toLocaleString("en-US", { hour: "numeric", hour12: false, timeZone: "America/Argentina/Buenos_Aires" }));
  return h >= 21 || h < 7;
}

function icono(tipo, dia) {
  const sol = '<circle cx="24" cy="24" r="9" fill="#ffd45e"/><g stroke="#ffd45e" stroke-width="3" stroke-linecap="round"><path d="M24 5v5M24 38v5M5 24h5M38 24h5M10.5 10.5l3.5 3.5M34 34l3.5 3.5M10.5 37.5l3.5-3.5M34 14l3.5-3.5"/></g>';
  const nube = (x, c) => `<path transform="translate(${x} 0)" d="M15 38h20a8 8 0 0 0 0-16 11 11 0 0 0-21 3 6.5 6.5 0 0 0 1 13z" fill="${c}"/>`;
  const luna = '<path d="M30 8a15 15 0 1 0 10 26A13 13 0 0 1 30 8z" fill="#e6ecf7"/>';
  if (!dia && esDeNoche()) {
    if (tipo === "sol") tipo = "luna";
    else if (tipo === "parcial") tipo = "luna_parcial";
  }
  const s = {
    luna: luna,
    luna_parcial: '<g transform="translate(-6 -6) scale(.8)">' + luna + "</g>" + nube(4, "#dfe7f3"),
    sol: sol,
    parcial: '<g transform="translate(-6 -6) scale(.8)">' + sol + "</g>" + nube(4, "#dfe7f3"),
    nublado: nube(-6, "#8fa2bd") + nube(2, "#dfe7f3"),
    lluvia: nube(0, "#b9c6d9") + '<g stroke="#6fa4f2" stroke-width="3" stroke-linecap="round"><path d="M18 42l-2 4M26 42l-2 4M34 42l-2 4"/></g>',
    tormenta: nube(0, "#8fa2bd") + '<path d="M26 36l-6 8h5l-3 6 8-9h-5l3-5z" fill="#ffd45e"/>'
  }[tipo] || "";
  return `<svg viewBox="0 0 48 48" aria-hidden="true">${s}</svg>`;
}

/* ---------- Vista General ---------- */

function localidadActual() {
  const lista = (estado.resumen && estado.resumen.localidades) || [];
  return lista.find(l => l.id === estado.localidad) || lista[0] || null;
}

function llenarSelector() {
  const sel = $("localidad");
  const lista = (estado.resumen && estado.resumen.localidades) || [];
  if (sel.options.length === lista.length && lista.length) return;
  sel.innerHTML = lista.map(l => `<option value="${esc(l.id)}">${esc(l.nombre)}</option>`).join("");
  if (!lista.some(l => l.id === estado.localidad) && lista[0]) estado.localidad = lista[0].id;
  sel.value = estado.localidad;
}

const f0 = t => Boolean(t.fuentes && t.fuentes.precipitacion);

/* El tiempo y el pronóstico de la localidad elegida (24/11/2026: antes se
   mostraba el de Bahía Blanca para todas). Si el servidor todavía no manda
   el de la localidad, se usa el de Bahía y se aclara. */
function tiempoLocal() {
  const loc = localidadActual();
  const r = estado.resumen || {};
  if (loc && loc.tiempo_actual && loc.tiempo_actual.disponible) return [loc.tiempo_actual, loc.nombre];
  return [r.tiempo_actual || {}, "Bahía Blanca"];
}
function pronosticoLocal() {
  const p = estado.pronostico || {};
  const loc = localidadActual();
  const propio = loc && p.por_localidad && p.por_localidad[loc.id];
  if (propio && (propio.dias || []).length) return [propio, loc.nombre];
  return [p, "Bahía Blanca"];
}

/* Tarjeta principal (01/12/2026): el cielo, la temperatura, el viento y la fila de
   datos de la localidad elegida. Todo sale del servidor (estación o modelo, con su
   fuente en "Ver más"); acá no se calcula ningún dato del tiempo. */
function pintarTiempo() {
  const [t, donde] = tiempoLocal();
  const [texto, tipo] = cielo(t.codigo_tiempo, t.nubosidad, t.precipitacion);
  $("temp").textContent = fmt(t.temperatura);
  $("cieloIcono").innerHTML = icono(tipo);
  $("cieloIcono").title = t.disponible ? texto : "";
  pintarCielo(tipo);
  const dir = punto(t.viento_dir);
  const viento = num(t.viento_vel) !== null ? `Viento: ${fmt(t.viento_vel)} km/h${dir ? " " + dir : ""}`
    : `Viento: ${t.viento_sin_medicion || "sin dato"}`;
  // Sin ráfaga medida no se muestra la del modelo (no se mezcla con el viento medido).
  const raf = num(t.rafagas) !== null ? `Ráfagas: ${fmt(t.rafagas)} km/h`
    : num(t.rafagas_sin_confirmar) !== null ? `Ráfagas: ${fmt(t.rafagas_sin_confirmar)} km/h (sin confirmar)`
    : (t.fuentes && t.fuentes.viento ? "Ráfagas: sin medición" : "");
  $("portadaViento").innerHTML = t.disponible ? esc(viento) + (raf ? `<i aria-hidden="true">|</i>` + esc(raf) : "") : "Sin datos del tiempo en este momento";
  $("portadaViento").title = dir ? "Viene del " + NOMBRE_PUNTO[dir] : "";

  // Lluvia de la última hora: solo de un pluviómetro de la localidad.
  const loc = localidadActual();
  const pluvio = loc && loc.pluviometro;
  $("lluviaAhora").textContent = num(t.precipitacion) === null ? "—" : fmt(t.precipitacion, 1) + " mm";
  $("lluviaHoy").textContent = pluvio && num(pluvio.hoy_mm) !== null ? `Hoy: ${fmt(pluvio.hoy_mm, 1)} mm`
    : num(t.precipitacion) === null ? (t.lluvia_sin_medicion || "sin pluviómetro") : "";
  $("presion").textContent = num(t.presion) === null ? "—" : fmt(t.presion) + " hPa";
  $("humedad").textContent = num(t.humedad) === null ? "—" : fmt(t.humedad) + " %";
  $("sensacion").textContent = num(t.sensacion_termica) === null ? "—" : fmt(t.sensacion_termica) + " °C";
  $("sensacionNota").textContent = num(t.sensacion_termica) === null ? "sin dato" : "";

  // De dónde sale cada dato: estación (con su edad) o modelo ("Ver más").
  const f = t.fuentes || {};
  const partes = [["temperatura", "Temperatura"], ["viento", "Viento"], ["rafagas", "Ráfagas"], ["humedad", "Humedad"], ["presion", "Presión"], ["precipitacion", "Lluvia"], ["sensacion_termica", "Sensación"]]
    .map(([k, nombre]) => `${nombre}: ${(k === "rafagas" && num(t.rafagas_sin_confirmar) !== null && f[k] ? f[k] + ", sin confirmar: más de 1,8 veces el viento medio del aeropuerto" : f[k]) || (k === "rafagas" && f.viento ? "sin medición" : k === "precipitacion" && t.lluvia_sin_medicion ? t.lluvia_sin_medicion : (t.fuente_modelo || "modelo europeo"))}`);
  $("fuenteTiempo").textContent = t.disponible ? `De dónde sale cada dato en ${donde} · ` + partes.join(" · ") : "";
}

/* El cielo de la portada: se dibuja según la altura del sol en la localidad (día,
   amanecer o atardecer, noche) y según el cielo de ahora (despejado, nublado, lluvia,
   tormenta). Es solo el fondo: no es una foto ni un dato. */
function alturaSol(lat, lon, fecha) {
  const r = Math.PI / 180, d = fecha || new Date();
  const dia = (Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()) - Date.UTC(d.getUTCFullYear(), 0, 0)) / 864e5;
  const g = 2 * Math.PI / 365 * (dia - 1 + (d.getUTCHours() - 12) / 24);
  const decl = 0.006918 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 0.006758 * Math.cos(2 * g) + 0.000907 * Math.sin(2 * g) - 0.002697 * Math.cos(3 * g) + 0.00148 * Math.sin(3 * g);
  const eq = 229.18 * (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g) - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g));
  const min = d.getUTCHours() * 60 + d.getUTCMinutes() + eq + 4 * lon;
  const ha = (min / 4 - 180) * r;
  const s = Math.sin(lat * r) * Math.sin(decl) + Math.cos(lat * r) * Math.cos(decl) * Math.cos(ha);
  return { altura: Math.asin(Math.max(-1, Math.min(1, s))) / r, tarde: min / 60 > 12 };
}

const SKYLINE = (() => {
  // Siluetas de edificios (genéricas), de izquierda a derecha.
  const alto = [14,22,18,30,26,12,34,40,28,20,16,46,52,36,24,18,30,22,14,26,38,30,20,12,18,24,16,10];
  let x = 0, d = "M0 80";
  alto.forEach((h, i) => { const w = 10 + (i * 7 % 9); d += `V${80 - h}H${x + w}`; x += w; });
  return `<path d="${d}V80Z"/><path d="M${x * 0.42} ${80 - 52}v-12h1.4v12z"/>`;
})();

function pintarCielo(tipo) {
  const loc = localidadActual();
  const s = alturaSol(loc ? loc.lat : RADAR_CENTRO[0], loc ? loc.lon : RADAR_CENTRO[1]);
  const fase = s.altura > 7 ? "dia" : s.altura > -6 ? (s.tarde ? "atardecer" : "amanecer") : "noche";
  const p = $("portada");
  if (p.dataset.fase === fase && p.dataset.cielo === tipo && $("portadaCielo").innerHTML) return;
  p.dataset.fase = fase; p.dataset.cielo = tipo;
  const cuantas = { sol: 1, parcial: 3, nublado: 6, lluvia: 7, tormenta: 7 }[tipo] || 3;
  const nubes = [[62,22,1.3],[80,12,1],[48,36,1.1],[90,34,1.4],[70,44,.9],[56,8,.8],[98,18,1.1]].slice(0, cuantas)
    .map(([x, y, e], i) => `<g class="nube n${i % 3}" transform="translate(${x * 4} ${y * 1.6}) scale(${e})"><path d="M0 26h70a14 14 0 0 0-4-27 22 22 0 0 0-40-6A16 16 0 0 0 0 26z"/></g>`).join("");
  const estrellas = fase === "noche" && cuantas < 6 ? Array.from({ length: 26 }, (_, i) =>
    `<circle cx="${(i * 97 % 400)}" cy="${(i * 53 % 90) + 4}" r="${i % 4 ? .7 : 1.2}"/>`).join("") : "";
  const lluvia = tipo === "lluvia" || tipo === "tormenta" ? `<g class="gotas">${Array.from({ length: 22 }, (_, i) =>
    `<path d="M${150 + (i * 23 % 250)} ${60 + (i * 17 % 50)}l-4 10"/>`).join("")}</g>` : "";
  const rayo = tipo === "tormenta" ? '<path class="rayo-cielo" d="M300 50l-14 26h10l-8 22 22-30h-11l9-18z"/>' : "";
  $("portadaCielo").innerHTML = `<svg viewBox="0 0 400 160" preserveAspectRatio="xMaxYMax slice">
    <g class="estrellas">${estrellas}</g>${fase === "noche" && cuantas < 6 ? '<circle class="luna-cielo" cx="330" cy="30" r="11"/>' : ""}
    ${fase === "dia" && cuantas < 6 ? '<circle class="sol-cielo" cx="335" cy="34" r="16"/>' : ""}
    <g class="nubes">${nubes}</g>${rayo}${lluvia}
    <g class="ciudad" transform="translate(150 80)">${SKYLINE}</g></svg>`;
}

const ICONO_FEN = {
  lluvia: '<path d="M12 3c-3 4.5-6 8-6 11a6 6 0 0 0 12 0c0-3-3-6.5-6-11z"/>',
  viento: '<path d="M3 9h11a3 3 0 1 0-3-3M3 14h15a3 3 0 1 1-3 3M3 19h7" fill="none" stroke-width="2" stroke-linecap="round"/>',
  granizo: '<circle cx="7" cy="8" r="3"/><circle cx="16" cy="7" r="2.5"/><circle cx="11" cy="15" r="3.2"/><circle cx="18" cy="16" r="2.2"/>',
  electrica: '<path d="M13 2 4 14h6l-2 8 10-13h-6l3-7z"/>'
};
const NIVEL_TXT = ["Sin tormentas", "Nivel 1 · Débil", "Nivel 2 · Moderado", "Nivel 3 · Fuerte", "Nivel 4 · Severo"];

// Bloque 9 (30/11/2026): "¿se acerca algo?" siempre dice algo, haya o no tormenta.
const FUENTES_TXT = { radar: "radar", "rayos": "rayos", "satélite": "satélite", estaciones: "estaciones" };
function pintarPrediccion(loc, conCuenta) {
  const caja = $("prediccion");
  const p = (loc && loc.prediccion) || { estado: "sin_datos", texto: "La predicción no se actualizó en los últimos minutos" };
  // Si ya está la cuenta regresiva de la tormenta, no se repite otra hora.
  let texto = p.texto || "";
  if (conCuenta && /^tormenta/.test(p.estado || "")) texto = texto.replace(/ llega en ~\d+ min,?/, " acercándose");
  const extra = [];
  const min = num(p.minutos);
  if (!conCuenta && min !== null && (p.estado === "tormenta" || p.estado === "lluvia")) {
    const hora = horaLocal(new Date(Date.now() + min * 60000).toISOString());
    extra.push(`cerca de las ${hora}` + (num(p.margen_min) ? ` (± ${fmt(p.margen_min)} min)` : ""));
  }
  if (p.confirmada && Array.isArray(p.fuentes)) extra.push("confirmada por " + p.fuentes.map(f => FUENTES_TXT[f] || f).join(", "));
  if (num(p.confianza_pct) !== null) extra.push(`acierta ${fmt(p.confianza_pct)} % de las veces`);
  // Con la cuenta regresiva o "está sobre" a la vista, la frase de tormenta repetía lo mismo.
  // Bloque 6 (01/12/2026): con el aviso único de lluvia, tampoco se repite la lluvia.
  const avisoTipo = loc && loc.aviso_llegada && loc.aviso_llegada.tipo;
  caja.classList.toggle("oculto", !!conCuenta &&
    (/^(tormenta|encima)/.test(p.estado || "") || (avisoTipo === "lluvia" && /^lluvia/.test(p.estado || ""))));
  // Pedido de Lucas (01/12/2026, 16:29): el cartel "Nada se acerca en las próximas 2 horas" no se muestra.
  if (p.estado === "nada") caja.classList.add("oculto");
  caja.dataset.e = p.estado || "sin_datos";
  caja.innerHTML = esc(texto) + (extra.length ? `<small>${esc(extra.join(" · "))}</small>` : "");
}

// Aviso único de llegada (plan de trabajo 2, bloque 6). Deja abierto el <div class="cuenta-txt">.
// Por la escala de nombres, la de menos de 35 dBZ se dice podría llegar (sin adjetivo).
const CLASE_TXT = { fuerte: "Tormenta fuerte", moderada: "Tormenta", debil: "Tormenta" };
function avisoLlegadaHtml(av, nombre) {
  // Pedido de Lucas (01/12/2026, 16:29): solo dos renglones, qué puede llegar y su certeza.
  const m = num(av.minutos_desde_ahora);
  const que = av.tipo === "lluvia" ? "Lluvia" : (CLASE_TXT[av.clase] || "Tormenta");
  const ac = av.acierto;
  const d10 = ac ? num(ac.de_cada_10) : null;
  const certeza = d10 === null ? "Certeza sin medir"
    : `Certeza ${fmt(d10)}/10` + (ac.medido_con === "verificador" ? "" : " en seguimiento");
  const posible = d10 === null || d10 <= 6;
  const titulo = m === null || m <= 2 ? `${que} llegando ahora a ${nombre}`
    : av.tipo === "tormenta" && (av.clase === "debil" || posible) ? `Podría llegar ${que.toLowerCase()} a ${nombre}`
    : posible ? `Podría llegar ${que.toLowerCase()} a ${nombre}` : `${que} llega a ${nombre}`;
  return `<div class="cuenta-txt"><strong>${esc(titulo)}</strong><br><small>${esc(certeza)}</small>`;
}

function pintarTormenta() {
  const loc = localidadActual();
  const nivel = $("nivelGeneral");
  $("focoNombre").textContent = loc ? loc.nombre : "—";
  pintarPrediccion(loc, loc && loc.con_datos && (num(loc.minutos_hasta_llegada) !== null || loc.sobre_la_localidad || loc.encima || !!loc.aviso_llegada));
  if (!loc || !loc.con_datos) {
    nivel.dataset.n = "0"; nivel.textContent = "Sin datos"; $("foco").dataset.n = "0";
    $("resumenLocal").textContent = "Todavía no hay análisis para esta localidad.";
    $("fenomenos").innerHTML = ""; $("llegada").classList.add("oculto"); $("celdaCercana").textContent = "";
    pintarMini("miniGranizo", null, "Sin datos"); pintarMini("miniRayos", null, "Sin datos");
    return;
  }
  const n = num(loc.nivel) || 0;
  nivel.dataset.n = String(n);
  $("foco").dataset.n = String(n);
  // Un 4 sin confirmar por una estación es "posible severo". Auditoría de la regla
  // (01/12/2026): cualquier nivel que no confirma una medición (por ejemplo, el viento
  // del modelo en Tornquist) también se dice "posible".
  const sinConfirmar = n > 0 && loc.nivel_confirmado === false;
  nivel.textContent = n === 4 && (sinConfirmar || /^posible/i.test(loc.etiqueta || "")) ? "Nivel 4 · Posible severo"
    : sinConfirmar ? (NIVEL_TXT[n] || "Nivel " + n).replace("· ", "· Posible ").replace(/Posible (\S)/, (m, c) => "Posible " + c.toLowerCase())
    : (NIVEL_TXT[n] || "Nivel " + n);
  // El título va con el nivel (incluye lo de los últimos minutos); si ahora
  // es distinto, se aclara abajo para que no parezca una contradicción.
  const titulo = (sinConfirmar ? "Posible (sin medición que lo confirme): " : "") +
    (loc.resumen || loc.resumen_ahora || (n ? loc.etiqueta : "Sin lluvia ni tormentas"));
  // Bloque 5 (30/11/2026): tormenta que se forma cerca, antes de verse en el radar.
  // Plan 2, bloque 8: con su acierto medido en vivo ("sin medir" hasta 30 casos).
  const fm = loc.formacion && loc.formacion.medicion;
  const formAc = fm ? (fm.estado === "medido" || fm.estado === "posible" ? ` · acierta ${fmt(fm.de_cada_10)} de cada 10` : " · acierto sin medir") : "";
  const form = loc.formacion && loc.formacion.texto
    ? `<span class="foco-ahora">${esc(loc.formacion.texto)} cerca${num(loc.formacion.distancia_km) !== null ? ` (a ~${fmt(loc.formacion.distancia_km)} km)` : ""}${esc(formAc)}</span>` : "";
  // Advertencia por calor (umbrales del SMN para Bahía Blanca), con su acierto si usa pronóstico.
  const cal = estado.resumen && estado.resumen.calor;
  const calAc = cal && cal.medicion ? (cal.medicion.estado === "medido" || cal.medicion.estado === "posible"
    ? ` · acierta ${fmt(cal.medicion.de_cada_10)} de cada 10` : " · acierto sin medir") : "";
  const calorTxt = cal && cal.texto && (cal.localidades || []).includes(loc.id)
    ? `<span class="foco-ahora">🌡️ ${esc(cal.texto)}${esc(calAc)}</span>` : "";
  $("resumenLocal").innerHTML = esc(titulo) + calorTxt +
    (loc.resumen_ahora && loc.resumen && loc.resumen_ahora !== loc.resumen ? `<span class="foco-ahora">En este momento: ${esc(loc.resumen_ahora.charAt(0).toLowerCase() + loc.resumen_ahora.slice(1))}</span>` : "") + form;

  const min = num(loc.minutos_hasta_llegada);
  const caja = $("llegada");
  const av = loc.aviso_llegada;
  // Plan 2, bloque 6 (01/12/2026): un solo aviso de llegada, con su acierto medido en vivo.
  if (av && !loc.sobre_la_localidad && !loc.encima) {
    caja.innerHTML = iconoAviso(av.tipo === "tormenta") + avisoLlegadaHtml(av, loc.nombre) + `</div>`;
    caja.classList.remove("oculto");
  } else if (min !== null && min > 2) {
    // Sin aviso único (cadena vieja): el mismo cartel corto, sin certeza medida.
    const conRayos = num(((loc.fenomenos || {}).electrica || {}).grado) > 0;
    caja.innerHTML = iconoAviso(conRayos) + avisoLlegadaHtml({ tipo: conRayos ? "tormenta" : "lluvia", minutos_desde_ahora: min }, loc.nombre) + `</div>`;
    caja.classList.remove("oculto");
  } else if (loc.encima || (loc.sobre_la_localidad && num(loc.sobre_la_localidad.minutos) > 0)
      || ((loc.sobre_la_localidad || min !== null) && hayAlgoEncima(loc))) {
    // Sin rayos cerca es lluvia, no tormenta (30/11/2026). 01/12/2026: también
    // cuando el radar ya mide lluvia encima (antes salía "llega en 60 min").
    const conRayosLoc = loc.encima === "tormenta" || num(((loc.fenomenos || {}).electrica || {}).grado) > 0;
    // Auditoría de la regla (01/12/2026): "sobre la localidad en los próximos 30 min" no es
    // "está sobre": se dice lo que dice la estructura, con su acierto del verificador.
    const sob = loc.sobre_la_localidad;
    const enCamino = sob && !loc.encima && min === null && num(sob.minutos) !== null && num(sob.minutos) > 0;
    const sm = sob && sob.medicion;
    const sobAc = sm && (sm.estado === "medido" || sm.estado === "posible") ? `Acierta ${fmt(sm.de_cada_10)} de cada 10` : "Acierto todavía sin medir";
    // 01/12/2026 (21:52): "encima" puede ser solo la cuenta de dónde estaría ahora lo que el
    // radar vio hace un rato. Si la tarjeta no mide lluvia ni rayos encima, no se afirma.
    const medido = hayAlgoEncima(loc);
    const edadP = num((loc.prediccion || {}).edad_radar_min) ?? num((estado.resumen || {}).frame_edad_minutos);
    caja.innerHTML = enCamino
      ? `<div class="cuenta-txt"><strong>Posible tormenta eléctrica sobre ${esc(loc.nombre)} en los próximos 30 min</strong><br><small>${esc(sobAc)}</small></div>`
      : medido ? `<div class="cuenta-txt"><strong>${conRayosLoc ? "La tormenta" : "La lluvia"} está sobre ${esc(loc.nombre)}</strong></div>`
      : `<div class="cuenta-txt"><strong>${conRayosLoc ? "Tormenta" : "Lluvia"} llegando ahora a ${esc(loc.nombre)}</strong><br><small>${esc("Según el movimiento del radar" + (edadP !== null ? ` de hace ${fmt(edadP)} min` : "") + " · todavía sin medir encima")}</small></div>`;
    caja.insertAdjacentHTML("afterbegin", iconoAviso(conRayosLoc || enCamino));
    caja.classList.remove("oculto");
  } else {
    caja.classList.add("oculto");
  }

  $("fenomenos").innerHTML = FENOMENOS.map(([k, nombre]) => {
    const f = (loc.fenomenos && loc.fenomenos[k]) || {};
    const g = num(f.grado) || 0;
    const barras = [1,2,3,4].map(i => `<i class="${i <= g ? "on" + g : ""}"></i>`).join("");
    let cat = f.categoria || "sin datos";
    if (g > 0 && !f.confirmado && !/^posible/i.test(cat)) cat = "posible · " + cat;
    if (num(f.minutos_desde_deteccion) > 0) cat += ` · hace ${fmt(f.minutos_desde_deteccion)} min`;
    if (f.en_calibracion) cat += " · en calibración";
    // Plan 2, bloque 12: lo que no mide una estación dice cuánto acierta (verificador único).
    const md = f.medicion;
    if (g > 0 && md) cat += md.estado === "medido" || md.estado === "posible" ? ` · acierta ${fmt(md.de_cada_10)} de cada 10` : " · sin medir";
    const [dato, detalles] = cifrasFenomeno(k, f, loc);
    return `<li data-g="${g}"><svg class="fen-icono" viewBox="0 0 24 24" aria-hidden="true">${ICONO_FEN[k]}</svg>
      <span class="nombre">${esc(nombre)}</span>
      ${dato ? `<span class="fen-dato">${esc(dato)}</span>` : ""}
      <span class="barra" role="img" aria-label="${esc(nombre)} nivel ${g} de 4">${barras}</span>
      <span class="cat">${esc(cat)}</span>
      ${detalles.length ? `<span class="fen-det">${detalles.map(esc).join("<br>")}</span>` : ""}</li>`;
  }).join("");

  // Con el aviso de llegada a la vista, "el radar no ve lluvia" lo contradecía (el seguimiento
  // no cuenta los ecos chicos que sí mira la predicción): en ese caso no se muestra.
  const sinEcos = !((estado.resumen && estado.resumen.tormentas) || []).length;
  $("celdaCercana").textContent = sinEcos && !caja.classList.contains("oculto") ? "" : textoCelda(loc);
  pintarMini("miniGranizo", (loc.fenomenos || {}).granizo, "Sin señal");
  pintarMini("miniRayos", (loc.fenomenos || {}).electrica, "Sin rayos");
}

// 01/12/2026 (captura de Lucas, 21:52): decía "Sin fenómenos" y abajo "La lluvia está
// sobre Bahía Blanca". "Está sobre" se dice solo si la tarjeta mide lluvia o rayos encima.
function hayAlgoEncima(loc) {
  const f = loc.fenomenos || {};
  return num((f.lluvia || {}).grado) > 0 || num((f.electrica || {}).grado) > 0;
}

function iconoAviso(tormenta) {
  return `<span class="aviso-icono" aria-hidden="true">${icono(tormenta ? "tormenta" : "lluvia", true)}</span>`;
}

// Granizo y rayos, chicos al lado del radar (el detalle con su nivel está en "Ver más").
function pintarMini(id, f, nada) {
  f = f || {};
  const g = num(f.grado) || 0, c = $(id);
  c.dataset.g = String(g);
  let txt = g > 0 ? (f.categoria || "nivel " + g) : (f.categoria && !/^sin\b|^no\b|^nada/i.test(f.categoria) ? f.categoria : nada);
  if (g > 0 && !f.confirmado && !/^posible/i.test(txt)) txt = "posible · " + txt;
  if (id === "miniRayos" && num(f.tasa_por_min) > 0) txt += ` · ${fmt(f.tasa_por_min, 1)}/min`;
  c.querySelector("span").textContent = txt.charAt(0).toUpperCase() + txt.slice(1);
}

// "BAHIA BLANCA CENTRO (CWOP)" -> "Bahia Blanca Centro"
const nombreEstacion = n => String(n || "").replace(/\s*\(.*?\)\s*/g, " ").trim().toLowerCase().replace(/(^|\s)\S/g, x => x.toUpperCase());

const FUENTE_TXT = { radar: "radar", estaciones: "estaciones", modelo: "modelo europeo", goes19: "satélite", radar_movido: "radar estimado" };
const fuenteTxt = f => String(f || "").split("+").map(x => FUENTE_TXT[x] || x).filter(Boolean).join(" + ");

/* Números que acompañan a cada nivel: [dato grande, renglones de detalle].
   Todo sale de lo que midió o calculó la estructura; si no hay número, no se inventa. */
function cifrasFenomeno(k, f, loc) {
  const det = [];
  const llega = (loc.al_llegar && loc.al_llegar[k]) || null;
  // "Al llegar" solo si todavía no llegó (30/11/2026: decía "puede llover al
  // llegar" con la tormenta encima).
  const minLlega = num(loc.minutos_hasta_llegada) > 2 && !loc.sobre_la_localidad ? num(loc.minutos_hasta_llegada) : null;
  const pluvio = loc.pluviometro || null;
  let dato = null;
  if (k === "lluvia") {
    if (num(f.mm_h) !== null && num(f.grado) > 0) dato = `${fmt(f.mm_h, 1)} mm/h`;
    else if (num(f.mm_1h) !== null) dato = `${fmt(f.mm_1h, 1)} mm en 1 h`;
    const ac = loc.acumulado_radar_mm || {};
    if (num(f.mm_3h) !== null) det.push(`Pluviómetro: ${fmt(f.mm_1h, 1)} mm en la última hora · ${fmt(f.mm_3h, 1)} mm en 3 h`);
    else if (num(ac["1h"]) >= 0.5 || num(ac["3h"]) >= 0.5) det.push(`Ya llovió: ${fmt(ac["1h"], 1)} mm en 1 h · ${fmt(ac["3h"], 1)} mm en 3 h (radar)`);
    if (pluvio && num(pluvio.hoy_mm) !== null) det.push(`Acumulado de hoy: ${fmt(pluvio.hoy_mm, 1)} mm` + (pluvio.estacion ? ` (${nombreEstacion(pluvio.estacion)})` : ""));
    if (llega && num(llega.mm_h) > 0 && minLlega !== null && f.cuando !== "al_llegar") det.push(`Cuando llegue la tormenta: ~${fmt(llega.mm_h, 0)} mm/h`);
    // El pronóstico del día solo si todavía no llovió (con lluvia medida confundía).
    const hoy = pronosticoLocal()[0].hoy;   // "dias" empieza mañana
    if (hoy && num(hoy.prob_lluvia) !== null && !(num(f.grado) > 0) && !(pluvio && num(pluvio.hoy_mm) > 0))
      det.push(`Pronóstico para hoy: ${fmt(hoy.prob_lluvia)} % de probabilidad de lluvia` + (num(hoy.lluvia_mm) > 0 ? ` (~${fmt(hoy.lluvia_mm, 1)} mm)` : ""));
  } else if (k === "viento") {
    if (num(f.rafaga_kmh) !== null) dato = `ráfagas ${fmt(f.rafaga_kmh)} km/h`;
    // Plan 2, bloque 9: de qué estación sale lo medido.
    const est = /medida en (.+)$/.exec(f.razon || "");
    if (est && /estaciones/.test(f.fuente || "")) det.push(`Medido en ${nombreEstacion(est[1])}`);
    if (num(f.viento_kmh) !== null) det.push(`Viento medio: ${fmt(f.viento_kmh)} km/h`);
    if (/sin medición reciente/.test(f.razon || "")) det.push("Sin medición reciente de las estaciones");
    const ro = loc && loc.rafaga_oficial;
    if (ro && num(ro.valor) !== null) det.push(`Ráfaga oficial en el aeropuerto (SMN): ${fmt(ro.valor)} km/h, hace ${fmt(ro.hace_min)} min`);
    if (llega && num(llega.rafaga_kmh) > num(f.rafaga_kmh || 0) && minLlega !== null) det.push(`Cuando llegue la tormenta: ráfagas de ~${fmt(llega.rafaga_kmh)} km/h`);
  } else if (k === "granizo") {
    const m = /(\d+)\s*dBZ/.exec(f.razon || "");
    if (m && num(f.grado) > 0) det.push(`Señal del radar: ${m[1]} dBZ (el granizo es posible desde 50)`);
    if (llega && num(llega.grado) > num(f.grado || 0) && minLlega !== null) det.push(`Cuando llegue la tormenta: granizo ${llega.categoria}`);
  } else if (k === "electrica") {
    if (num(f.tasa_por_min) > 0) dato = `${fmt(f.tasa_por_min, 1)} rayos/min`;
    if (num(f.grado) > 0) det.push("A menos de 30 km de la localidad");
  }
  // El nivel puede venir de la tormenta que llega: que se note.
  if (dato && f.cuando === "al_llegar") dato = dato.replace(/(\d[\d.,]*)/, "~$1") + " al llegar";
  if (num(f.grado) > 0 && f.fuente) det.push(`Fuente: ${fuenteTxt(f.fuente)}`);
  return [dato, det];
}

/* Lo que ClimaAR está vigilando en este momento (todo con la edad calculada ahora). */
function pintarVivo() {
  const r = estado.resumen || {};
  const frame = r.frame_actual_utc, edad = num(r.frame_edad_minutos);
  const chip = (id, valor, detalle, estadoChip) => {
    const c = $(id);
    c.querySelector("b").textContent = valor;
    if (detalle !== undefined) c.querySelector("small").textContent = detalle;
    c.dataset.estado = estadoChip || "ok";
  };
  chip("chipRadar", frame ? horaLocal(frame) : "sin imagen",
    edad !== null ? `hace ${fmt(edad)} min` : "—",
    !frame ? "mal" : r.radar_retrasado || (edad !== null && edad > 20) ? "atraso" : "ok");
  const ts = r.tormentas || [];
  // 30/11/2026: antes contaba como "tormenta fuerte" cualquier eco rojo.
  const conRayos = ts.filter(esTormenta).length;
  chip("chipTormentas", String(ts.length), conRayos ? `${conRayos} con rayos` : "ecos en 240 km", conRayos ? "activo" : "ok");
  const ry = r.rayos || {};
  chip("chipRayos", ry.disponible ? String(ry.ultimos_10_min ?? 0) : "sin datos",
    ry.disponible ? `últimos 10 min · ${fmt(ry.ultima_hora)} en la hora` : "satélite sin datos nuevos",
    !ry.disponible ? "atraso" : ry.ultimos_10_min > 0 ? "activo" : "ok");
  const amb = r.ambiente || "—";
  const ambCorto = amb.replace(/^Ambiente\s+/i, "").replace(/\s+a tormentas$/i, "");
  const favorable = (r.ambiente_detalle && r.ambiente_detalle.nivel)
    ? /^favorable/.test(r.ambiente_detalle.nivel)
    : /muy favorable|favorable/i.test(amb) && !/poco|no favorable|desfavorable/i.test(amb);
  // 30/11/2026: con tormentas con rayos a la vista decía "poco favorable" (es lo
  // que calcula el modelo): manda lo que se ve, y el modelo queda como dato.
  // Plan 2, bloque 12: el modelo solo, sin nada en el radar ni en el satélite, no es "favorable".
  const ad = r.ambiente_detalle || {};
  const med = ad.medicion;
  const medTxt = med ? (med.estado === "medido" || med.estado === "posible" ? `acierta ${fmt(med.de_cada_10)} de cada 10` : "sin medir") : "";
  if (conRayos && !favorable) chip("chipAmbiente", "tormentas activas", `el modelo lo daba ${ambCorto.toLowerCase()}`, "activo");
  else if (favorable && ad.nivel && !ad.confirmado) chip("chipAmbiente", "energía según el modelo", "nada se está formando", "ok");
  else chip("chipAmbiente", ambCorto.replace(/\s*\(no es seguro:.*\)$/i, ""),
    "para tormentas" + (favorable && medTxt ? ` · ${medTxt}` : "") + ((ad.no_es_seguro || []).length ? " · no es seguro" : ""),
    favorable ? "activo" : "ok");

  const aviso = $("avisoAtraso");
  if (frame && edad !== null && edad > 15) {
    aviso.textContent = `El radar se publicó hace ${fmt(edad)} min. Mientras llega la imagen nueva, ClimaAR sigue estimando dónde están las tormentas con el satélite, los rayos y las estaciones.`;
    aviso.classList.remove("oculto");
  } else aviso.classList.add("oculto");

  const pr = r.precision;
  $("precisionTray").textContent = pr && num(pr.mediana_km) !== null
    ? ` Error típico de posición a ${pr.minutos} minutos: ${fmt(pr.mediana_km, 1)} km (medido en las últimas ${fmt(pr.muestras)} comparaciones).` : "";
}

/* Plan 2, bloque 11: el único resumen de aciertos (verificador). Solo números medidos. */
function pintarAciertos() {
  const a = estado.resumen && estado.resumen.aciertos;
  const lista = (a && a.herramientas) || [];
  if (!lista.length) {
    $("aciertosResumen").textContent = "El control de aciertos no se actualizó en las últimas 2 horas.";
    $("aciertosLista").innerHTML = "";
    return;
  }
  const medidas = lista.filter(h => h.estado === "medido" || h.estado === "posible");
  const desde = a.desde_utc ? new Date(a.desde_utc).toLocaleDateString("es-AR", { day: "numeric", month: "numeric", timeZone: "America/Argentina/Buenos_Aires" }) : null;
  $("aciertosResumen").textContent = medidas.length
    ? `${medidas.length} de ${lista.length} avisos ya tienen su acierto medido con casos reales` + (desde ? ` (desde el ${desde}).` : ".")
    : `Todavía no hay ${fmt(a.casos_minimos || 30)} casos de ningún aviso para decir cuánto acierta` + (desde ? ` (se mide desde el ${desde}).` : ".");
  $("aciertosLista").innerHTML = lista.map(h => {
    const n = h.estado === "medido" || h.estado === "posible"
      ? `${fmt(h.de_cada_10)} de cada 10` : h.estado;
    const det = [];
    if (num(h.casos)) det.push(`${fmt(h.casos)} casos`);
    if (num(h.anticipacion_mediana_min) !== null) det.push(`avisa ~${fmt(h.anticipacion_mediana_min)} min antes`);
    if (num(h.pasaron) && num(h.pasaron_avisadas_pct) !== null) det.push(`de ${fmt(h.pasaron)} que pasaron, ${fmt(h.pasaron_avisadas_pct)} % tuvo aviso`);
    // Rayos "severa": qué vino después (pedido de Lucas, 02/12/2026), solo lo medido.
    const DESPUES = { solo_rayos: "solo rayos", lluvia_fuerte: "lluvia fuerte", rafaga: "ráfaga de 70 km/h o más",
                      rafaga_y_lluvia_fuerte: "ráfaga y lluvia fuerte", sin_estacion: "sin estación que lo mida" };
    if (h.despues && typeof h.despues === "object") {
      const partes = Object.entries(h.despues).map(([k, v]) => `${DESPUES[k] || k}: ${fmt(v)}`);
      if (partes.length) det.push("Después vino: " + partes.join(", "));
    }
    det.push("Se controla: " + (h.que_se_controla || ""));
    return `<li data-e="${esc(h.estado || "")}"><b>${esc(h.nombre || h.id)}</b><span class="ac-num">${esc(n)}</span><small>${esc(det.join(" · "))}</small></li>`;
  }).join("");
}

function pintarLocalidades() {
  const lista = (estado.resumen && estado.resumen.localidades) || [];
  $("localidadesGrid").innerHTML = lista.map(l => {
    const n = num(l.nivel) || 0, min = num(l.minutos_hasta_llegada);
    const sub = min !== null && min > 2 ? `llega en ~${fmt(min)} min` : (l.sobre_la_localidad || min !== null || l.encima) ? (!hayAlgoEncima(l) ? (l.encima ? "lluvia llegando" : (l.resumen || "sin tormentas")) : num(((l.fenomenos || {}).electrica || {}).grado) > 0 ? "tormenta encima" : "lloviendo")
      : (l.formacion && l.formacion.texto && !n) ? l.formacion.texto.toLowerCase()
      : (l.resumen || l.resumen_ahora || (n ? l.etiqueta : "sin tormentas"));
    return `<button class="loc${l.id === estado.localidad ? " elegida" : ""}" data-id="${esc(l.id)}" data-n="${n}">
      <span class="loc-nivel">${n || "–"}</span><span class="loc-nombre">${esc(l.nombre)}</span>
      <span class="loc-sub${min !== null ? " llega" : ""}">${esc(sub)}</span></button>`;
  }).join("");
  $("localidadesGrid").querySelectorAll(".loc").forEach(b => b.addEventListener("click", () => {
    elegirLocalidad(b.dataset.id);
    $("foco").scrollIntoView({ behavior: "smooth", block: "start" });
  }));
}

/* Nombres (30/11/2026, bloque 2 del plan). El color del radar mide la lluvia,
   no la fuerza de la tormenta: un eco rojo puede ser un chaparrón de pocos
   minutos. Por eso cada eco se nombra por su lluvia, y "Tormenta" solo si el
   satélite ve rayos en la celda. Tormenta fuerte y severa salen de varias
   evidencias juntas (nivel de cada localidad), nunca del color.
   MUY_FUERTE es el nombre viejo de INTENSO (puede quedar en datos guardados). */
const INTENSIDAD_TXT = { DEBIL: "Lluvia débil", MODERADO: "Lluvia moderada", FUERTE: "Lluvia fuerte", INTENSO: "Lluvia fuerte", MUY_FUERTE: "Lluvia fuerte" };
const esTormenta = t => num(t.rayos_cerca) > 0;
function nombreCelda(t) {
  // Auditoría de la regla (01/12/2026): la lluvia se nombra con la misma escala que la
  // tarjeta de la localidad (dBZ del núcleo -> mm/h); el color queda solo si falta el dBZ.
  const lluvia = t.lluvia_nucleo ? "Lluvia " + t.lluvia_nucleo : (INTENSIDAD_TXT[t.nivel_intensidad] || "Eco de lluvia");
  return esTormenta(t) ? `Tormenta · ${lluvia.toLowerCase()}` : lluvia;
}
const TENDENCIA_TXT = { FORTALECIENDOSE: "creciendo", CRECIENDO: "creciendo", DEBILITANDOSE: "debilitándose", ESTABLE: "estable" };
function nivelIntensidad(t) {
  const i = num(t.intensidad) || 0;
  return i >= 6 ? 4 : i >= 5 ? 3 : i >= 3 ? 2 : 1;   // escala del radar 1-6 → 1-4
}

function orgTexto(t) {
  const o = t.organizacion;
  if (!o || !o.etiqueta) return "";
  return o.celdas_en_sistema > 1 ? ` · ${o.etiqueta.toLowerCase()} (${o.celdas_en_sistema} celdas, ${fmt(o.largo_km)} km)` : ` · ${o.etiqueta.toLowerCase()}`;
}

function pintarListaTormentas() {
  const ts = (estado.resumen && estado.resumen.tormentas) || [];
  const loc = localidadActual();
  const org = estado.resumen && estado.resumen.organizacion;
  // Bloque 3 (30/11/2026): cómo están organizadas (aisladas, dispersas, en sistema o en línea).
  $("cuentaTormentas").textContent = ts.length ? `${ts.length} en 240 km` + (org && org.etiqueta ? ` · ${org.etiqueta}` : "") : "";
  if (!ts.length) {
    $("listaTormentas").innerHTML = '<li class="vacia">El radar no ve lluvia ni tormentas en los 240 km. ClimaAR sigue vigilando cada imagen nueva.</li>';
    return;
  }
  const p = loc ? [loc.lat, loc.lon] : RADAR_CENTRO;
  const orden = ts.map(t => ({ t, d: distKm(p, [t.lat, t.lon]) }))
    .sort((a, b) => (nivelIntensidad(b.t) >= 3) - (nivelIntensidad(a.t) >= 3) || a.d - b.d).slice(0, 6);
  $("listaTormentas").innerHTML = orden.map(({ t, d }) => {
    const n = nivelIntensidad(t);
    const donde = NOMBRE_PUNTO[punto(rumbo(p, [t.lat, t.lon]))] || "";
    const mov = t.direccion && num(t.velocidad_kmh) > 2
      ? `va hacia el ${NOMBRE_PUNTO[t.direccion] || t.direccion}` + (t.movimiento_dudoso ? " (velocidad incierta)" : ` a ${fmt(t.velocidad_kmh)} km/h`)
      : "casi quieta";
    const tend = TENDENCIA_TXT[t.tendencia_area];
    const hist = historiaTexto(t, p, loc ? loc.nombre : "el radar");
    // Plan 2, punto 5: el tope de la nube según el satélite (dato vertical aparte del radar).
    const tp = t.tope;
    const topeTxt = tp && (num(tp.temperatura_c) !== null || num(tp.altura_km) !== null)
      ? `<br><span class="suave">Tope de la nube (satélite${tp.hora_utc ? ", " + horaLocal(tp.hora_utc) : ""}): `
        + [num(tp.temperatura_c) !== null ? `${fmt(tp.temperatura_c)} °C` : null,
           num(tp.altura_km) !== null ? `~${fmt(tp.altura_km, 1)} km de altura` : null].filter(Boolean).join(" · ") + "</span>" : "";
    return `<li data-n="${n}"><span class="num">N.º ${esc(t.id)}</span>
      <div><b>${esc(nombreCelda(t))}</b>${num(t.tamano_km2) ? ` · ${esc(fmt(t.tamano_km2))} km²` : ""}${tend ? ` · ${esc(tend)}` : ""}${orgTexto(t)}
      <br><span class="suave">a ${esc(fmt(d))} km al ${esc(donde)} de ${esc(loc ? loc.nombre : "el radar")} · ${esc(mov)}</span>${topeTxt}
      ${hist.length ? `<details class="historia"><summary>Su historia</summary>${hist.map(x => `<p>${esc(x)}</p>`).join("")}<button class="boton chico" data-ver="${esc(t.id)}">Ver en el mapa</button></details>` : ""}</div></li>`;
  }).join("");
  $("listaTormentas").querySelectorAll("[data-ver]").forEach(b => b.addEventListener("click", () => {
    const t = ts.find(x => String(x.id) === b.dataset.ver);
    if (!t || !mapa.m) return;
    $("mapa").scrollIntoView({ behavior: "smooth", block: "center" });
    mapa.m.setView([t.lat, t.lon], Math.max(mapa.m.getZoom(), 8));
    fichaTormenta(t);
  }));
}

/* Historia de una tormenta con lo que guardó el seguimiento (24/11/2026,
   sugerencia de Alex): desde cuándo se la sigue, de dónde vino, cuántos km
   recorrió, su máximo y cuánto ganó o perdió. Nada se calcula acá: sale todo
   de la estructura. */
const NIVEL_ECO = ["", "lluvia débil", "lluvia moderada", "lluvia fuerte", "lluvia fuerte con núcleo intenso"];
const ecoTxt = i => NIVEL_ECO[nivelIntensidad({ intensidad: i })] || "eco de lluvia";
function duracionTxt(min) {
  min = Math.round(num(min) || 0);
  if (min < 60) return `${min} min`;
  const h = Math.floor(min / 60), m = min % 60;
  return `${h} h${m ? " " + m + " min" : ""}`;
}
function historiaTexto(t, p, nombre) {
  const h = t.historia;
  if (!h || !num(h.minutos)) return [];
  const lineas = [`ClimaAR la sigue hace ${duracionTxt(h.minutos)} (desde las ${horaLocal(h.desde_utc)}).`];
  if (h.inicio) {
    const d0 = distKm(p, h.inicio);
    const donde = NOMBRE_PUNTO[punto(rumbo(p, h.inicio))] || "";
    lineas.push(`Apareció a ${fmt(d0)} km al ${donde} de ${nombre} y recorrió ${fmt(h.recorrido_km)} km.`);
  }
  const ahora = num(t.intensidad), max = num(h.intensidad_max), ini = num(h.intensidad_inicio);
  if (max !== null) {
    lineas.push(`Su máximo: ${ecoTxt(max)}${h.intensidad_max_utc ? ", a las " + horaLocal(h.intensidad_max_utc) : ""}.`);
    if (ahora !== null) {
      const nAhora = nivelIntensidad({ intensidad: ahora }), nMax = nivelIntensidad({ intensidad: max });
      const nIni = ini !== null ? nivelIntensidad({ intensidad: ini }) : nAhora;
      lineas.push(nAhora < nMax ? `Ahora: ${ecoTxt(ahora)}. Perdió fuerza desde su máximo.`
        : nAhora > nIni ? `Ahora: ${ecoTxt(ahora)}. Se fortaleció desde que apareció (${ecoTxt(ini)}).`
        : `Ahora: ${ecoTxt(ahora)}, igual que en su máximo.`);
    }
  }
  if (num(h.tamano_max_km2) > (num(t.tamano_km2) || 0) * 1.1 && num(t.tamano_km2)) lineas.push(`Tamaño: ${fmt(t.tamano_km2)} km² (el mayor que tuvo: ${fmt(h.tamano_max_km2)} km²).`);
  return lineas;
}

/* Ficha de una tormenta en el mapa: aparece al tocar el eco y se va al
   cerrarla (en el mapa no queda ningún círculo ni línea fija). */
function fichaTormenta(t) {
  const loc = localidadActual();
  const p = loc ? [loc.lat, loc.lon] : RADAR_CENTRO;
  const mov = t.direccion && num(t.velocidad_kmh) > 2
    ? `Va hacia el ${NOMBRE_PUNTO[t.direccion] || t.direccion}` + (t.movimiento_dudoso ? " (velocidad incierta)" : ` a ${fmt(t.velocidad_kmh)} km/h`) : "Casi quieta";
  // En el mapa, la ficha corta (la historia completa está en la lista).
  const h = historiaTexto(t, p, loc ? loc.nombre : "el radar").filter(x => /^(ClimaAR la sigue|Su máximo|Ahora)/.test(x));
  const lineas = [mov + ".", ...h];
  L.popup({ className: "ficha", maxWidth: 230, autoPanPadding: [10, 10] })
    .setLatLng([t.lat, t.lon])
    .setContent(`<b>N.º ${esc(t.id)} · ${esc(nombreCelda(t))}</b>${esc(orgTexto(t))}` +
      (num(t.tamano_km2) ? ` · ${esc(fmt(t.tamano_km2))} km²` : "") + lineas.map(x => `<br>${esc(x)}`).join(""))
    .openOn(mapa.m);
}

function tormentaCercana(latlng, maxKm) {
  const ts = (estado.resumen && estado.resumen.tormentas) || [];
  const c = ts.map(t => ({ t, d: distKm([latlng.lat, latlng.lng], [t.lat, t.lon]) })).sort((a, b) => a.d - b.d)[0];
  return c && c.d <= maxKm ? c.t : null;
}

function distKm(a, b) {
  const r = Math.PI / 180, dLat = (b[0] - a[0]) * r, dLon = (b[1] - a[1]) * r;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a[0] * r) * Math.cos(b[0] * r) * Math.sin(dLon / 2) ** 2;
  return 12742 * Math.asin(Math.sqrt(h));
}
function rumbo(a, b) {
  const r = Math.PI / 180;
  const y = Math.sin((b[1] - a[1]) * r) * Math.cos(b[0] * r);
  const x = Math.cos(a[0] * r) * Math.sin(b[0] * r) - Math.sin(a[0] * r) * Math.cos(b[0] * r) * Math.cos((b[1] - a[1]) * r);
  return (Math.atan2(y, x) / r + 360) % 360;
}

/* Describe la tormenta más cercana: dónde está y hacia dónde va.
   La hora de llegada solo la da el sistema (no se calcula acá). */
function textoCelda(loc) {
  const ts = (estado.resumen && estado.resumen.tormentas) || [];
  if (!ts.length) return "El radar no ve lluvia ni tormentas en la zona.";
  const p = [loc.lat, loc.lon];
  // Primero la tormenta (con rayos) más cercana; si no hay, el eco de lluvia.
  const cerca = ts.map(t => ({ t, d: distKm(p, [t.lat, t.lon]) })).sort((a, b) => a.d - b.d);
  const c = cerca.find(x => esTormenta(x.t)) || cerca[0];
  // 30/11/2026: si llueve encima (eco sin rayos) y la tormenta está lejos, se dicen las dos cosas.
  const radio = Math.max(8, num(loc.radio_km) || 0);
  const encima = cerca[0].d <= radio && cerca[0] !== c ? `Llueve sobre ${loc.nombre}. ` : "";
  const donde = NOMBRE_PUNTO[punto(rumbo(p, [c.t.lat, c.t.lon]))];
  let txt = encima + (esTormenta(c.t) ? `Tormenta más cercana: a ${fmt(c.d)} km al ${donde}`
    : `Lluvia más cercana (sin rayos): a ${fmt(c.d)} km al ${donde}`);
  if (c.t.direccion && num(c.t.velocidad_kmh) > 2) {
    txt += `, se mueve hacia el ${NOMBRE_PUNTO[c.t.direccion] || c.t.direccion}`;
    txt += c.t.movimiento_dudoso ? " (velocidad incierta)" : ` a ${fmt(c.t.velocidad_kmh)} km/h`;
  }
  // 30/11/2026: decir si va hacia la localidad o no.
  if (c.d <= radio) return `${esTormenta(c.t) ? "La tormenta" : "La lluvia"} está sobre ${loc.nombre}.`;
  if (num(c.t.rumbo_grados) !== null && num(c.t.velocidad_kmh) > 2 && !c.t.movimiento_dudoso) {
    const haciaLoc = rumbo([c.t.lat, c.t.lon], p);
    const dif = Math.abs(((num(c.t.rumbo_grados) - haciaLoc + 540) % 360) - 180);
    txt += dif <= 35 ? `: viene hacia ${loc.nombre}` : dif >= 100 ? `: se aleja de ${loc.nombre}` : `: pasa de costado, no va hacia ${loc.nombre}`;
  }
  if (c.t.tendencia_area === "DEBILITANDOSE") txt += " y se está debilitando";
  else if (c.t.tendencia_area === "FORTALECIENDOSE" || c.t.tendencia_area === "CRECIENDO") txt += " y está creciendo";
  return txt + ".";
}

/* ---------- Mapa ---------- */

const mapa = { m: null, radar: null, capas: null };
let animRadar = null;

// Bahía Blanca, White y Cerri están pegadas: sus nombres se muestran
// solo cuando están elegidas (si no, al tocar el círculo).
const OFFSET = { right: [4, 0], left: [-4, 0], top: [0, -4], bottom: [0, 4] };
const CERCANAS = new Set(["bahia_blanca", "ingeniero_white", "general_cerri"]);
const LADO = { bahia_blanca: "top", general_cerri: "left", ingeniero_white: "bottom", punta_alta: "right", medanos: "left", tornquist: "left", sierra_de_la_ventana: "right" };

const RADAR_CENTRO = [-38.7342, -62.1654];
const RADAR_KM = 240;

// Mapa base (cartografía, anillos y nombres según el acercamiento). Lo usan
// el radar de la vista General y el satélite de la vista Meteorólogos.
function crearMapaBase(id, fuente) {
  const m = L.map(id, { zoomControl: true, attributionControl: true, zoomSnap: 0.25, minZoom: 6, maxZoom: 12 });
  m.fitBounds(cuadroRadar(), { padding: [0, 0] });
  m.attributionControl.addAttribution("Cartografía: Natural Earth, IGN · " + fuente);
  // Capas: tierra abajo, la imagen en el medio, y rutas, límites, ríos y
  // nombres arriba (finos) para ubicar lo que se ve sin taparlo.
  [["tierra", 200], ["encima", 450]].forEach(([n, z]) => {
    m.createPane(n); m.getPane(n).style.zIndex = z; m.getPane(n).style.pointerEvents = "none";
  });
  // Detalle de calles solo al acercarse mucho (zoom 10 o más), sin nombres:
  // los nombres son los propios (BAHRA). Con los de CARTO había nombres
  // repetidos o encimados (30/11/2026, bloque 10).
  L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}{r}.png", {
    minZoom: 10, maxZoom: 12, subdomains: "abcd", pane: "tierra",
    attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> · © <a href="https://carto.com/attributions">CARTO</a>'
  }).addTo(m);
  cargarCartografia(m);
  anillos(m);
  const zoomInicial = m.getZoom();
  const zoomClase = () => {
    const z = m.getZoom(), c = m.getContainer().classList;
    c.toggle("lejos", z < zoomInicial + 0.75);
    c.toggle("medio", z < zoomInicial + 1.75);   // White y Cerri, pegadas a Bahía
  };
  m.on("zoomend", zoomClase); zoomClase();
  return m;
}

function iniciarMapa() {
  if (mapa.m || !window.L) return;
  mapa.m = crearMapaBase("mapa", "Radar: SINARAME RMA10");
  mapa.capas = L.layerGroup().addTo(mapa.m);
  // Tocar un eco muestra la ficha de esa tormenta (la más cercana a 25 km).
  mapa.m.on("click", e => {
    if (animRadar && animRadar.activa()) return;
    const t = tormentaCercana(e.latlng, 25);
    if (t) fichaTormenta(t);
  });
}

function cuadroRadar() {
  const dLat = RADAR_KM / 110.574, dLon = RADAR_KM / (111.32 * Math.cos(RADAR_CENTRO[0] * Math.PI / 180));
  return [[RADAR_CENTRO[0] - dLat, RADAR_CENTRO[1] - dLon], [RADAR_CENTRO[0] + dLat, RADAR_CENTRO[1] + dLon]];
}

// Anillos de distancia desde el radar, hasta su alcance (240 km).
function anillos(m) {
  [50, 100, 150, 200, 240].forEach(km => {
    L.circle(RADAR_CENTRO, { radius: km * 1000, pane: "encima", color: km === RADAR_KM ? "#5fd0e0" : "#9fb1cc", weight: km === RADAR_KM ? 1.5 : 1, opacity: km === RADAR_KM ? .7 : .35, fill: false, dashArray: km === RADAR_KM ? null : "2 6", interactive: false }).addTo(m);
    // Etiqueta al noroeste, lejos de las ciudades y del centro.
    const ang = -40 * Math.PI / 180, dLat = km * Math.cos(ang) / 110.574, dLon = km * Math.sin(ang) / (111.32 * Math.cos(RADAR_CENTRO[0] * Math.PI / 180));
    L.marker([RADAR_CENTRO[0] + dLat, RADAR_CENTRO[1] + dLon], { pane: "encima", interactive: false, icon: L.divIcon({ className: "anillo-km", html: km + " km", iconSize: [48, 14] }) }).addTo(m);
  });
  L.circleMarker(RADAR_CENTRO, { pane: "encima", radius: 3, color: "#5fd0e0", fillOpacity: 1, interactive: false }).addTo(m);
}

const ESTILO_CARTO = {
  tierra: { pane: "tierra", stroke: true, color: "#34507a", weight: 1, fillColor: "#16233a", fillOpacity: 1 },
  lagos: { pane: "tierra", stroke: false, fillColor: "#0b1524", fillOpacity: 1 },
  rios: { pane: "encima", color: "#3f7fbf", weight: 1.2, opacity: .7 },
  provincias: { pane: "encima", color: "#c9d6ea", weight: 1.2, opacity: .55, dashArray: "6 4" },
  rutas: { pane: "encima", color: "#e2b86b", weight: 1, opacity: .45 },
  partidos: { pane: "encima", color: "#8fa6c8", weight: .8, opacity: .5 }
};

let cartografia = null;
async function cargarCartografia(m) {
  try {
    if (!cartografia) cartografia = fetch("cartografia.json").then(r => r.json());
    const g = await cartografia;
    // Las localidades de ClimaAR se dibujan aparte (con su nombre).
    const ya = new Set(["Bahía Blanca", "Punta Alta", "Tornquist", "Médanos", "Ingeniero White", "General Daniel Cerri", "Sierra de la Ventana"]);
    // Un partido que se llama igual que su ciudad (Coronel Pringles, Tres
    // Arroyos...) mostraba el nombre dos veces a pocos km: queda la ciudad.
    const ciudades = new Set(g.features.filter(f => f.properties.capa === "ciudades").map(f => f.properties.nombre));
    L.geoJSON(g, {
      filter: f => f.properties.capa !== "ciudades" || !ya.has(f.properties.nombre),
      onEachFeature: (f, capa) => {
        if (f.properties.capa === "nombre_partido" && !ya.has(f.properties.nombre) && !ciudades.has(f.properties.nombre)) capa.bindTooltip(f.properties.nombre, { permanent: true, direction: "center", className: "etiqueta-partido" });
      },
      style: f => ESTILO_CARTO[f.properties.capa] || {},
      pointToLayer: (f, ll) => f.properties.capa === "nombre_partido"
        ? L.circleMarker(ll, { pane: "encima", radius: 0, opacity: 0, fillOpacity: 0, interactive: false })
        : L.circleMarker(ll, { pane: "encima", radius: 2.5, color: "#c9d6ea", weight: 1, fillOpacity: 1, interactive: false, className: (f.properties.rango ?? 9) > 8 ? "punto-menor" : "" })
        .bindTooltip(f.properties.nombre, { permanent: true, direction: "right", className: "etiqueta-ciudad" + ((f.properties.rango ?? 9) > 8 ? " menor" : ""), offset: [3, 0] }),
      interactive: false
    }).addTo(m);
  } catch (e) { /* sin cartografía: el mapa sigue funcionando */ }
}

// La imagen del radar y la del satélite usan exactamente el mismo cuadro, el
// mismo con el que la estructura pasa de píxel a latitud/longitud; el
// servidor ya las manda con las filas en la proyección del mapa
// (radar_visual.filas_mercator). Antes el radar usaba otro cuadro (hasta
// 1,3 km distinto en los bordes) y las imágenes quedaban 3,6 km al sur.
function limitesRadar() {
  return cuadroRadar();
}

function urlImagen(ruta, clave) {
  return API + ruta + (ruta.includes("?") ? "&" : "?") + "f=" + encodeURIComponent(clave || "");
}

function ponerImagenRadar(ruta, clave) {
  if (!mapa.m) return;
  const url = urlImagen(ruta, clave);
  if (mapa.radar) mapa.radar.setUrl(url);
  else mapa.radar = L.imageOverlay(url, limitesRadar(), { opacity: .9 }).addTo(mapa.m);
}

function pintarMapa() {
  iniciarMapa();
  if (!mapa.m) return;
  const r = estado.resumen || {};
  const frame = r.frame_actual_utc || "";
  if (frame !== estado.frameMostrado && !(animRadar && animRadar.activa())) {
    ponerImagenRadar((r.radar && r.radar.imagen) || "/radar/mapa", frame);
    estado.frameMostrado = frame;
  }
  dibujarLocalidades(mapa.capas, r.localidades);
  if (sat.capas) dibujarLocalidades(sat.capas, r.localidades);

  if (animRadar && animRadar.activa()) return;
  const edad = num(r.frame_edad_minutos);
  $("radarHora").textContent = frame ? `Imagen del radar de las ${horaLocal(frame)}` + (edad !== null ? ` (hace ${fmt(edad)} min)` : "") + (r.radar_retrasado ? " · el radar viene atrasado" : "") : "Sin imagen del radar.";
}

// Solo el nombre de cada localidad, sin círculos ni trazos: la lluvia se ve
// sola. Las mismas en el radar y en el satélite (antes el satélite no las
// tenía y mostraba otros pueblos).
function dibujarLocalidades(capa, lista) {
  capa.clearLayers();
  (lista || []).forEach(l => {
    if (num(l.lat) === null) return;
    const sel = l.id === estado.localidad;
    L.circleMarker([l.lat, l.lon], { pane: "encima", radius: sel ? 4 : 3, color: "#fff", weight: 1, fillColor: sel ? "#5fd0e0" : "#fff", fillOpacity: 1 })
      .bindTooltip(l.nombre, { permanent: true, direction: LADO[l.id] || "right", className: "etiqueta-ciudad localidad" + (sel ? " elegida" : "") + (CERCANAS.has(l.id) && !sel ? " menor" : ""), offset: OFFSET[LADO[l.id] || "right"] })
      .on("click", () => elegirLocalidad(l.id))
      .addTo(capa);
  });
}

// Baja una imagen y avisa cuando ya está (o si falló o tardó demasiado).
function precargar(url, ms = 45000) {
  return new Promise(ok => {
    const img = new Image();
    const t = setTimeout(() => ok(false), ms);
    img.onload = () => { clearTimeout(t); ok(true); };
    img.onerror = () => { clearTimeout(t); ok(false); };
    img.src = url;
  });
}

// Animación de imágenes con botón "Último" para volver al instante más nuevo
// sin esperar a que termine la vuelta.
// 30/11/2026: arranca apenas hay 2 imágenes bajadas y solo muestra las que ya
// llegaron (antes cambiaba a imágenes que todavía no estaban y el mapa quedaba
// vacío; esperar a todas hacía que el satélite tardara demasiado en arrancar).
function crearAnimador({ boton, botonUltimo, textoBoton, cargar, poner, rotulo, alVolver }) {
  let reloj = null;
  let vuelta = 0;          // cambia en cada arranque: corta las bajadas viejas
  const volver = () => {
    vuelta++;
    if (reloj) clearInterval(reloj);
    reloj = null;
    boton.textContent = textoBoton;
    alVolver();
  };
  boton.addEventListener("click", async () => {
    if (reloj || boton.dataset.cargando) { volver(); delete boton.dataset.cargando; return; }
    const mia = ++vuelta;
    boton.dataset.cargando = "1";
    boton.textContent = "Cargando…";
    try {
      const todos = await cargar();
      if (!todos.length) throw new Error("sin imágenes");
      const listos = new Array(todos.length).fill(false);
      let hechas = 0, sig = 0, i = 0;
      const arrancar = () => {
        if (reloj || mia !== vuelta) return;
        boton.textContent = "Pausa";
        reloj = setInterval(() => {
          // Siguiente imagen que ya llegó (en orden).
          for (let n = 0; n < todos.length; n++) {
            const k = i % todos.length;
            i++;
            if (listos[k]) { poner(todos[k]); rotulo("Animación · " + horaLocal(todos[k].hora) + (hechas < todos.length ? ` · cargando ${hechas}/${todos.length}` : "")); break; }
          }
        }, 700);
      };
      const trabajar = async () => {
        while (sig < todos.length && mia === vuelta) {
          const k = sig++;
          listos[k] = await precargar(todos[k].url);
          hechas++;
          if (!reloj && mia === vuelta) boton.textContent = `Cargando ${hechas}/${todos.length}`;
          if (listos.filter(Boolean).length >= 2) arrancar();
        }
      };
      await Promise.all([trabajar(), trabajar(), trabajar()]);
      if (mia !== vuelta) return;
      if (!reloj) throw new Error("sin imágenes");
    } catch (e) {
      if (mia === vuelta) {
        boton.textContent = textoBoton;
        rotulo("No se pudo cargar la animación.");
      }
    } finally {
      if (mia === vuelta || !reloj) delete boton.dataset.cargando;
    }
  });
  botonUltimo.addEventListener("click", () => { delete boton.dataset.cargando; volver(); });
  return { activa: () => reloj !== null };
}

function isoDeClave(t) {
  t = String(t);
  return `${t.slice(0,4)}-${t.slice(4,6)}-${t.slice(6,8)}T${t.slice(8,10)}:${t.slice(10,12)}:00Z`;
}

/* ---------- Satélite GOES-19 (vista Meteorólogos) ---------- */

const sat = { modo: "ambos", rutaVista: null, frames: [], k: -1, enVivo: true, vel: 1, reloj: null, claveVista: null, m: null, capas: null, nubes: null, rayos: null, radar: null, mostrada: null, datosRayos: [], finRayos: null, ultimaImagen: null, framesRadar: null, mostradaSeg: null };

function iniciarSatelite() {
  if (sat.m || !window.L) return;
  sat.m = crearMapaBase("mapaSat", "Satélite: NOAA GOES-19");
  sat.capas = L.layerGroup().addTo(sat.m);
  dibujarLocalidades(sat.capas, estado.resumen && estado.resumen.localidades);
  sat.rayos = L.layerGroup().addTo(sat.m);
  sat.m.on("move", medirMira);
  sat.m.on("move", pedirTope);
  sat.m.on("move", pedirRadarPunto);
  elegirModo(sat.modo);
}

// 02/12/2026: tres modos. Con el radar encima las nubes van en gris y los topes de tormenta
// con líneas (el radar usa casi todos los colores); solo satélite, con todos los colores.
function rutaNubes(ruta) {
  return sat.modo === "ambos" ? ruta + (ruta.includes("?") ? "&" : "?") + "modo=gris" : ruta;
}

function ponerNubes(ruta, clave) {
  if (!sat.m) return;
  sat.claveVista = clave;
  sat.rutaVista = ruta;
  pedirTope();
  const url = urlImagen(rutaNubes(ruta), clave);
  if (sat.nubes) sat.nubes.setUrl(url);
  else sat.nubes = L.imageOverlay(url, cuadroRadar(), { opacity: .95 }).addTo(sat.m);
  sat.nubes.setOpacity(sat.modo === "radar" ? 0 : .95);
}

function elegirModo(modo) {
  sat.modo = modo;
  document.querySelectorAll(".modo[data-modo]").forEach(b => b.setAttribute("aria-selected", String(b.dataset.modo === modo)));
  $("radarEncima").checked = modo !== "satelite";
  $("escalaSat").classList.toggle("oculto", modo !== "satelite");
  $("escalaSatGris").classList.toggle("oculto", modo !== "ambos");
  $("escalaRadar").classList.toggle("oculto", modo === "satelite");
  $("miraTope").style.display = modo === "radar" ? "none" : "";   // solo radar: el tope queda en el panel
  $("satRotulo").textContent = { ambos: "GOES-19 canal 13 (gris) + RMA10", satelite: "GOES-19 canal 13 (infrarrojo)", radar: "RMA10 (ZH máx)" }[modo];
  if (sat.rutaVista) ponerNubes(sat.rutaVista, sat.claveVista);
  radarSobreSatelite(sat.enVivo ? null : sat.mostradaSeg);
  pedirRadarPunto();
}

// Rayos como en Windy: un rayito chico por cada rayo (la cantidad se ve
// sola por cuántos hay juntos). Se muestran los 10 min que terminan en la
// imagen que se está viendo, así acompañan la animación. Destellan los de
// los últimos 5 min de esa imagen; los de los últimos 2 min, con brillo.
const RAYO_SVG = '<svg viewBox="0 0 16 22" aria-hidden="true"><path d="M10 0 2 12h5l-2 10 9-13H9l3-9z"/></svg>';
const RAYOS_VENTANA_S = 600;
const MIRA_KM = 15;

function rayosHasta(finSeg) {
  return (sat.datosRayos || []).filter(r => r[2] <= finSeg && r[2] > finSeg - RAYOS_VENTANA_S);
}

function pintarRayos(finSeg) {
  sat.finRayos = finSeg;
  sat.rayos.clearLayers();
  const lista = rayosHasta(finSeg).sort((a, b) => a[2] - b[2]);   // los nuevos quedan arriba
  lista.forEach(p => {
    const edad = (finSeg - p[2]) / 60;
    const clase = edad <= 2 ? "rayo nuevo brillo" : edad <= 5 ? "rayo nuevo" : "rayo";
    L.marker([p[0], p[1]], {
      pane: "encima", interactive: false, keyboard: false,
      icon: L.divIcon({ className: "icono-rayo", html: `<span class="${clase}" style="animation-delay:-${(Math.random() * 1.6).toFixed(2)}s">${RAYO_SVG}</span>`, iconSize: [10, 14], iconAnchor: [5, 7] })
    }).addTo(sat.rayos);
  });
  medirMira();
}

// Mira fija en el centro del mapa: cuántos rayos hay alrededor (15 km) y su
// densidad, en los 10 min de la imagen que se está viendo.
function medirMira() {
  if (!sat.m || sat.finRayos == null) return;
  const c = sat.m.getCenter(), centro = [c.lat, c.lng];
  // Con muchas tormentas los rayos vienen agrupados: [lat, lon, seg, cantidad].
  const n = rayosHasta(sat.finRayos).filter(r => distKm(centro, [r[0], r[1]]) <= MIRA_KM)
    .reduce((s, r) => s + (num(r[3]) || 1), 0);
  const area = Math.PI * MIRA_KM * MIRA_KM;
  $("pcRayos").textContent = fmt(n);
  $("miraDato").textContent = n ? `${fmt(n / area * 100, 1)} por 100 km²` : "sin rayos cerca";
  pintarMovimiento(centro);
}

// Tormenta más cercana a la cruz (50 km): hacia dónde va y a qué velocidad (seguimiento).
function pintarMovimiento(centro) {
  const ts = (estado.resumen && estado.resumen.tormentas) || [];
  const c = ts.map(t => ({ t, d: distKm(centro, [t.lat, t.lon]) })).sort((a, b) => a.d - b.d)[0];
  if (!c || c.d > 50) { $("pcMov").textContent = "Ninguna a 50 km"; $("pcMovDet").textContent = ""; return; }
  const v = num(c.t.velocidad_kmh);
  $("pcMov").textContent = (c.t.direccion ? "hacia el " + c.t.direccion : "sin rumbo claro") + (v !== null ? ` · ${fmt(v)} km/h` : "");
  $("pcMovDet").textContent = `a ${fmt(c.d)} km de la cruz` + (c.t.movimiento_dudoso ? " · movimiento dudoso" : "");
}

// Reflectividad del radar en la cruz, en la imagen de radar de la misma hora.
let radarPuntoTimer = null, radarPuntoN = 0;
function pedirRadarPunto() {
  if (radarPuntoTimer) return;
  radarPuntoTimer = setTimeout(async () => {
    radarPuntoTimer = null;
    if (!sat.m) return;
    const c = sat.m.getCenter(), n = ++radarPuntoN;
    const f = !sat.enVivo && sat.mostradaSeg != null ? radarDeLaHora(sat.mostradaSeg) : null;
    if (!sat.enVivo && !f) { $("pcRadar").textContent = "sin imagen de esa hora"; $("pcRadarHora").textContent = ""; return; }
    try {
      const r = await pedir(`/radar/punto?lat=${c.lat.toFixed(4)}&lon=${c.lng.toFixed(4)}` + (f ? `&clave=${f.clave}` : ""), 15000);
      if (n !== radarPuntoN) return;
      $("pcRadar").textContent = !r.dentro ? "fuera de los 240 km" : num(r.dbz) !== null ? `${fmt(r.dbz)} dBZ` : "sin eco";
      $("pcRadarHora").textContent = r.hora_utc ? "imagen de las " + horaLocal(r.hora_utc) : "";
    } catch (e) { if (n === radarPuntoN) $("pcRadar").textContent = "no disponible"; }
  }, 300);
}

// Plan 2 (02/12/2026): temperatura MEDIDA del tope en la cruz, como Windy. Se pide al
// servidor el dato del canal 13 en ese punto (no el color de la imagen), con la hora de
// la imagen que se está viendo. Mientras se arrastra se pide como mucho cada 300 ms.
let topeTimer = null, topePedido = 0;
function pedirTope() {
  if (topeTimer) return;
  topeTimer = setTimeout(async () => {
    topeTimer = null;
    if (!sat.m || !sat.claveVista) return;
    const c = sat.m.getCenter(), clave = sat.claveVista, n = ++topePedido;
    const caja = $("miraTope");
    try {
      const r = await pedir(`/satelite/tope/${clave}?lat=${c.lat.toFixed(4)}&lon=${c.lng.toFixed(4)}`, 20000);
      if (n !== topePedido) return;   // llegó una respuesta vieja: hay otra más nueva
      if (!r.dentro) { caja.innerHTML = "Fuera de los 240 km"; }
      else if (num(r.temperatura_c) === null) { caja.innerHTML = `Sin dato del satélite<small>${horaLocal(r.hora_utc)}</small>`; }
      else caja.innerHTML = `Tope <b>${fmt(r.temperatura_c, 1)} °C</b> · ${horaLocal(r.hora_utc)}<small>${esc(r.tipo || "")}</small>`;
      caja.classList.remove("oculto");
      $("pcTope").textContent = r.dentro && num(r.temperatura_c) !== null ? `${fmt(r.temperatura_c, 1)} °C` : "—";
      $("pcTipo").textContent = r.dentro ? (r.tipo || "") + (r.hora_utc ? " · " + horaLocal(r.hora_utc) : "") : "";
      const cb = num(r.cambio_10min_c);
      $("pcCambio").textContent = cb === null ? "sin imagen anterior" : Math.abs(cb) < 1 ? "sin cambio"
        : (cb < 0 ? "se enfrió " : "se calentó ") + fmt(Math.abs(cb), 1) + " °C";
    } catch (e) {
      if (n === topePedido) { caja.innerHTML = "Temperatura del tope no disponible"; caja.classList.remove("oculto"); }
    }
  }, 300);
}

// 01/12/2026: con la animación del satélite, el radar de encima quedaba quieto en la
// última imagen. Ahora acompaña: en cada imagen del satélite se pone la del radar de la
// misma hora (la más cercana, hasta 10 min de diferencia; si no hay, no se muestra).
function radarSobreSatelite(horaSeg) {
  if (!sat.m) return;
  if (!$("radarEncima").checked) {
    if (sat.radar) { sat.m.removeLayer(sat.radar); sat.radar = null; }
    return;
  }
  let url;
  if (horaSeg != null) {
    const f = radarDeLaHora(horaSeg);
    if (!f) { if (sat.radar) sat.radar.setOpacity(0); return; }
    url = urlImagen("/radar/mapa/" + f.clave, f.clave);
  } else {
    url = urlImagen((estado.resumen && estado.resumen.radar && estado.resumen.radar.imagen) || "/radar/mapa", estado.frameMostrado || "");
  }
  if (sat.radar) { sat.radar.setUrl(url); sat.radar.setOpacity(.85); }
  else sat.radar = L.imageOverlay(url, limitesRadar(), { opacity: .85 }).addTo(sat.m);
}

function radarDeLaHora(seg) {
  let mejor = null;
  for (const f of sat.framesRadar || []) {
    const d = Math.abs(f.seg - seg);
    if (d <= 600 && (!mejor || d < mejor.d)) mejor = { ...f, d };
  }
  return mejor;
}

async function cargarFramesRadarSat() {
  try {
    const s = await pedir("/secuencia");
    sat.framesRadar = (s.frames || []).filter(f => f.timestamp)
      .map(f => ({ clave: f.timestamp, seg: Date.parse(isoDeClave(f.timestamp)) / 1000 }));
    // Se precargan para que el radar no llegue tarde a cada imagen del satélite.
    sat.framesRadar.forEach(f => { const im = new Image(); im.src = urlImagen("/radar/mapa/" + f.clave, f.clave); });
  } catch (e) { sat.framesRadar = []; }
}

async function cargarSatelite() {
  iniciarSatelite();
  if (!sat.m) return;
  try {
    const s = await pedir("/satelite", 30000);
    const lista = s.imagenes || [];
    const ultima = lista[lista.length - 1];
    sat.frames = lista.map(f => ({ ruta: f.imagen, clave: f.clave, hora: f.hora_utc, seg: Date.parse(f.hora_utc) / 1000 }));
    armarBarra();
    sat.datosRayos = ((s.rayos && s.rayos.lista) || []).filter(r => Array.isArray(r) && num(r[0]) !== null && num(r[2]) !== null);
    sat.ultimaImagen = ultima || null;
    if (!sat.enVivo || sat.reloj) return;          // mirando otra hora o reproduciendo
    if (ultima && ultima.clave !== sat.mostrada) {
      ponerNubes(ultima.imagen, ultima.clave);
      sat.mostrada = ultima.clave;
    }
    sat.k = sat.frames.length - 1;
    $("satBarra").value = sat.k;
    pedirRadarPunto();
    radarSobreSatelite();
    // Vista "Último": los rayos más nuevos que haya (aunque el satélite tarde).
    const masNuevo = sat.datosRayos.reduce((m, r) => Math.max(m, r[2]), 0);
    const finImagen = ultima ? Date.parse(ultima.hora_utc) / 1000 : 0;
    pintarRayos(Math.max(masNuevo, finImagen) || Date.now() / 1000);
    const n = rayosHasta(sat.finRayos).reduce((s, r) => s + (num(r[3]) || 1), 0);
    $("satHora").textContent = ultima
      ? `Imagen del satélite de las ${horaLocal(ultima.hora_utc)} · ${n ? n + " rayos en los últimos 10 min" : "sin rayos en los últimos 10 min"}`
      : "El satélite no está disponible en este momento.";
  } catch (e) {
    $("satHora").textContent = "El satélite no está disponible en este momento.";
  }
}

/* ---------- Pronóstico ---------- */

function pintarDias() {
  const [p, donde] = pronosticoLocal();
  $("tituloDias").textContent = "Próximos 3 días en " + donde;
  const dias = (p && p.dias) || [];
  if (!dias.length) { $("dias").innerHTML = '<p class="pie" style="grid-column:1/-1">El pronóstico no está disponible en este momento.</p>'; return; }
  $("dias").innerHTML = dias.slice(0, 3).map(d => {
    const fecha = new Date(d.fecha + "T12:00:00-03:00");
    const nombre = isNaN(fecha) ? d.fecha : fecha.toLocaleDateString("es-AR", { weekday: "long", day: "numeric", timeZone: "America/Argentina/Buenos_Aires" });
    const [texto, tipo] = cielo(d.codigo_tiempo, null, null);
    const dir = punto(d.viento_direccion);
    return `<div class="dia"><div class="fecha">${esc(nombre)}</div>${icono(tipo, true)}
      <div class="temps">${esc(fmt(d.maxima))}° <span>${esc(fmt(d.minima))}°</span></div>
      <div class="mas">${esc(texto)}</div>
      <div class="mas">Lluvia ${esc(fmt(d.prob_lluvia))} %${num(d.lluvia_mm) > 0 ? " · " + esc(fmt(d.lluvia_mm, 1)) + " mm" : ""}</div>
      <div class="mas">Viento ${esc(fmt(d.viento))} km/h${dir ? " " + esc(dir) : ""}</div>
      <div class="mas">Ráfagas ${esc(fmt(d.rafagas))} km/h</div></div>`;
  }).join("") + (p.ejemplo ? '<p class="pie" style="grid-column:1/-1">Datos de ejemplo (solo en el boceto).</p>' : "");
}

/* ---------- Vista Meteorólogos ---------- */

const NOMBRES_ES = {
  indice_elevacion_c: "índice de elevación corregido (°C; negativo = inestable)",
  indice_elevacion_modelo_c: "índice de elevación del modelo solo (°C)",
  indice_elevacion_satelite_c: "índice de elevación medido por GOES-19 (°C)",
  corregido: "qué se corrigió con la estación", control_satelite: "control con el satélite",
  estacion_temperatura: "estación de la temperatura", estacion_temperatura_utc: "hora de la temperatura",
  estacion_humedad: "estación de la humedad", estacion_humedad_utc: "hora de la humedad",
  modelo_hora_utc: "hora del modelo", satelite_hora_utc: "hora del satélite (último despejado)",
  temperature_2m: "temperatura (°C)", dew_point_2m: "punto de rocío (°C)", pressure_msl: "presión a nivel del mar (hPa)",
  cape: "CAPE, energía para tormentas (J/kg)", freezing_level_height: "altura de congelamiento (m)",
  total_column_integrated_water_vapour: "agua precipitable (mm)",
  temperature_850hPa: "temperatura 850 hPa (°C)", temperature_700hPa: "temperatura 700 hPa (°C)", temperature_500hPa: "temperatura 500 hPa (°C)",
  wind_speed_850hPa: "viento 850 hPa (km/h)", wind_direction_850hPa: "dirección 850 hPa (°)",
  wind_speed_500hPa: "viento 500 hPa (km/h)", wind_direction_500hPa: "dirección 500 hPa (°)",
  relative_humidity_700hPa: "humedad 700 hPa (%)", relative_humidity_500hPa: "humedad 500 hPa (%)",
  obsTime_utc: "hora de la observación", viento_kt: "viento (nudos)", visibilidad_millas: "visibilidad (millas)",
  cizalladura_850_500_kmh: "cizalladura 850-500 hPa (km/h)", gradiente_850_500_c_km: "gradiente térmico 850-500 (°C/km)",
  humedad_media_minima_pct: "humedad media mínima (%)"
};
const ETIQ = s => NOMBRES_ES[s] || String(s).replace(/_utc$/, "").replace(/_/g, " ");
const valor = (k, v) => typeof v === "number" ? fmt(v, Number.isInteger(v) ? 0 : 2) : (/_utc$/.test(k) ? horaLocal(v) : v);
function kv(obj, claves) {
  if (!obj || typeof obj !== "object") return '<p class="pie">Sin datos.</p>';
  const filas = (claves || Object.keys(obj)).filter(k => obj[k] !== null && obj[k] !== undefined && typeof obj[k] !== "object")
    .map(k => `<dt>${esc(ETIQ(k))}</dt><dd>${esc(valor(k, obj[k]))}</dd>`).join("");
  return filas ? `<dl class="kv">${filas}</dl>` : '<p class="pie">Sin datos.</p>';
}
function tabla(cab, filas) {
  return `<div class="tabla"><table><thead><tr>${cab.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${
    filas.map(f => `<tr>${f.map(c => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const bloque = (titulo, html, abierto) => `<details${abierto ? " open" : ""}><summary>${esc(titulo)}</summary><div class="cuerpo">${html}</div></details>`;

async function cargarMeteo() {
  cargarSatelite();
  const st = $("meteoEstado");
  try {
    const [intel, radar, pred] = await Promise.all([pedir("/inteligencia", 40000), pedir("/radar"), pedir("/prediccion/en-vivo").catch(() => null)]);
    pintarMeteo(intel || {}, radar || {}, pred || {});
    st.textContent = "Actualizado " + horaLocal(new Date().toISOString()) + " · frame del radar " + horaLocal(radar.frame_actual_utc);
  } catch (e) {
    st.textContent = "No se pudieron cargar los datos completos. Se reintenta solo.";
  }
}

function pintarMeteo(intel, radar, pred) {
  const abiertos = new Set([...document.querySelectorAll("#meteoContenido details[open] summary")].map(s => s.textContent));
  const final = intel.resultado_final || {};
  const tipo = final.tipo_tiempo || {};
  const storm = intel.inteligencia_tormenta || {};
  const meteo = intel.estado_meteorologico || {};
  const evol = intel.prediccion_evolucion || {};
  const partes = [];

  partes.push(bloque("Estado del radar y del sistema", kv({
    frame_radar: horaLocal(radar.frame_actual_utc), edad_min: radar.frame_edad_minutos, estado_radar: radar.estado_radar,
    retrasado: radar.radar_retrasado ? "sí" : "no", nucleos_detectados: (radar.nucleos || []).length,
    sincronizados: intel.sincronizacion ? (intel.sincronizacion.sincronizados ? "sí" : "no") : "—",
    nowcast: horaLocal(intel.sincronizacion && intel.sincronizacion.nowcast)
  })));

  const nuc = (radar.nucleos || []).map(n => {
    const g = n.georreferencia || {}, m = n.movimiento || {}, d = n.dbz || {};
    return [n.track_id ?? n.nucleo_id, fmt(d.max, 1), fmt(d.p95, 1), fmt(g.distancia_bahia_km), punto(m.direccion_grados) || "—", m.tendencia || "—", fmt(m.cambio_area_pct)];
  });
  // Auditoría de la regla (01/12/2026): sin la "Intensidad" por color (otra escala que la
  // de la tarjeta) ni la "Conf." (un puntaje que nunca se midió).
  partes.push(bloque("Núcleos del radar", nuc.length ? tabla(["Celda","dBZ máx","dBZ p95","Dist. BB km","Va hacia","Tendencia","Área %"], nuc) : '<p class="pie">Sin núcleos.</p>'));

  const locs = tipo.localidades || {};
  const filasLoc = Object.keys(locs).map(k => {
    const l = locs[k], f = l.fenomenos || {}, c = x => { const v = f[x] || {}; return `${v.grado ?? "—"} ${v.categoria || ""}${v.grado > 0 && !v.confirmado ? " (posible)" : ""}`; };
    const ac = l.acumulado_radar_mm || {};
    return [l.nombre || k, (l.calificacion && l.calificacion.grado) ?? "—", c("lluvia"), c("viento"), c("granizo"), c("electrica"), num(l.minutos_hasta_llegada) === null ? "—" : fmt(l.minutos_hasta_llegada) + " min", fmt(ac["1h"], 1) + " / " + fmt(ac["3h"], 1), fmt(l.dbz_entorno_20km, 1)];
  });
  partes.push(bloque("Por localidad", tabla(["Localidad","Nivel","Lluvia","Viento","Granizo","Rayos","Llega en","Radar mm 1h/3h","dBZ 20 km"], filasLoc)));

  const fuentes = Object.keys(locs).map(k => {
    const f = (locs[k].fenomenos) || {};
    return `<p class="subt">${esc(locs[k].nombre || k)}</p><ul class="lista">${FENOMENOS.map(([x, n]) => {
      const v = f[x] || {}; const r = (v.razones || []).join("; ");
      return `<li>${esc(n)}: fuente ${esc(v.fuente || "—")}${v.en_calibracion ? " · en calibración" : ""}${r ? " · " + esc(r) : ""}</li>`; }).join("")}</ul>`;
  }).join("");
  partes.push(bloque("Fuente de cada fenómeno", fuentes || '<p class="pie">Sin datos.</p>'));

  const amb = meteo.ambiente_actual || {};
  partes.push(bloque("Ambiente (modelo europeo)", `<p class="subt">${esc((tipo.ambiente && tipo.ambiente.etiqueta) || "")}</p>` + kv(tipo.ambiente, ["cape","cizalladura_850_500_kmh","gradiente_850_500_c_km","humedad_media_minima_pct"]) +
    // Plan 2, bloque 8: índice de elevación con la superficie medida y control con el satélite.
    '<p class="subt">Corregido con estaciones (Bahía Blanca)</p>' + kv((tipo.ambiente && tipo.ambiente.ambiente_corregido) || {}, ["indice_elevacion_c","indice_elevacion_modelo_c","indice_elevacion_satelite_c","corregido","estacion_temperatura","estacion_temperatura_utc","estacion_humedad","estacion_humedad_utc","modelo_hora_utc","satelite_hora_utc","control_satelite"]) +
    '<p class="subt">Perfil</p>' + kv(amb, ["temperature_2m","dew_point_2m","pressure_msl","cape","freezing_level_height","total_column_integrated_water_vapour","temperature_850hPa","temperature_700hPa","temperature_500hPa","wind_speed_850hPa","wind_direction_850hPa","wind_speed_500hPa","wind_direction_500hPa","relative_humidity_700hPa","relative_humidity_500hPa"])));

  partes.push(bloque("Aeropuerto (SAZB)", kv(meteo.observacion_sazb, ["estacion","obsTime_utc","edad_minutos","temperatura_c","punto_rocio_c","viento_kt","direccion_viento","presion_hpa","visibilidad_millas"])));

  // Auditoría de la regla (01/12/2026): fuera las "probabilidades" de intensificarse o
  // debilitarse y la "confianza" (nunca se midieron); quedan los errores medidos.
  const res = Object.fromEntries(Object.entries(evol.resumen || {}).filter(([k]) =>
    !/^promedio_(intensificacion|debilitamiento|confianza)$/.test(k)));
  const met = res.metricas_por_horizonte || {};
  const filasH = Object.keys(met).map(h => { const m = met[h] || {}; return [h + " min", ...Object.keys(m).slice(0, 4).map(k => typeof m[k] === "number" ? fmt(m[k], 1) : String(m[k]))]; });
  const cabH = Object.keys(met).length ? ["Horizonte", ...Object.keys(met[Object.keys(met)[0]] || {}).slice(0, 4).map(ETIQ)] : [];
  partes.push(bloque("Predicción entre frames", `<p class="pie">${esc(pred.nota || "")}</p>` + kv(res) + (filasH.length ? '<p class="subt">Por horizonte</p>' + tabla(cabH, filasH) : "")));

  const g = storm.goes19 || {};
  const prod = g.productos || {};
  const filasG = Object.keys(prod).map(k => { const p = prod[k] || {}, s = p.statistics || {}, src = p.source || {}; return [k, p.status || "—", fmt(src.age_minutes, 1), fmt(s.min, 1), fmt(s.p10, 1), fmt(s.mean, 1)]; });
  partes.push(bloque("Satélite GOES-19", kv({ adquisicion: g.acquisition, generado: horaLocal(g.generated_at_utc) }) + (filasG.length ? tabla(["Producto","Estado","Edad min","Mín","p10","Media"], filasG) : "")));

  // Auditoría de la regla (01/12/2026): el motor viejo (Storm Engine) mostraba un "índice
  // híbrido de severidad", una duración y porcentajes que nunca se midieron, y decía
  // "sin tormenta" mientras la región tenía tormentas con rayos. Se saca de la página;
  // lo que vale es la tarjeta de cada localidad.

  $("meteoContenido").innerHTML = partes.join("");
  // Pestaña "Tormentas" del mapa: lleva a los núcleos del radar.
  document.querySelectorAll("#meteoContenido details summary").forEach(sm => {
    if (sm.textContent === "Núcleos del radar") sm.parentElement.id = "tormentasMeteo";
  });
  document.querySelectorAll("#meteoContenido details").forEach((d, i) => {
    const t = d.querySelector("summary").textContent;
    if (abiertos.size ? abiertos.has(t) : i === 0) d.open = true;
  });
}

/* ---------- Ciclo de actualización ---------- */

// 01/12/2026 (pedido de Lucas): al volver a la página (el celular la deja congelada con
// lo de horas antes, por ejemplo "Nivel 2 · Moderado" con lluvia que ya paró) se veían
// los datos viejos como si fueran de ahora hasta recargar a mano. Ahora, si lo que hay
// en pantalla tiene más de 1 min, la tarjeta se marca "Actualizando…" (atenuada) hasta
// que llegan los datos nuevos, y se reintenta cada 5 s (pedido corto) hasta lograrlo.
let reintento = null;
function marcarActualizando(si) {
  $("general").classList.toggle("actualizando", si);
  $("vivoTexto").textContent = si ? "Actualizando…" : "En vivo";
}
async function actualizarGeneral() {
  const viejo = !estado.ultimaAct || Date.now() - estado.ultimaAct > 60 * 1000;
  if (viejo && estado.ultimaAct) marcarActualizando(true);
  clearTimeout(reintento);
  try {
    estado.resumen = await pedir("/resumen", viejo ? 8000 : 20000);
    estado.ultimaAct = Date.now();
    marcarActualizando(false);
    $("sinConexion").classList.add("oculto");
    llenarSelector(); pintarVivo(); pintarTormenta(); pintarLocalidades(); pintarAciertos(); pintarMapa(); pintarListaTormentas(); pintarTiempo();
  } catch (e) {
    avisarDatosViejos();
    // Mientras lo de la pantalla esté viejo, se reintenta rápido (solo con la página a la vista).
    if (viejo && !document.hidden && estado.vista === "general") reintento = setTimeout(actualizarGeneral, 5000);
  }
}

// 30/11/2026: el celular mostraba datos de horas antes (pestaña restaurada o
// sin conexión) como si fueran de ahora. Si no hay datos nuevos hace más de
// 3 min se avisa arriba y se reintenta; al volver a la pestaña se pide todo.
const CARGA_PAGINA = Date.now();
function avisarDatosViejos() {
  const caja = $("sinConexion");
  caja.textContent = estado.ultimaAct
    ? `Sin datos nuevos desde las ${horaLocal(new Date(estado.ultimaAct).toISOString())}: lo de abajo puede estar desactualizado. Reintentando…`
    : "No se pudo conectar con el servidor. Reintentando…";
  caja.classList.remove("oculto");
}
let ultimoIntento = 0;
function refrescarSiViejo(forzar) {
  if (document.hidden) return;
  // Página abierta hace más de 6 h: se recarga entera (trae el código nuevo).
  if (Date.now() - CARGA_PAGINA > 6 * 3600 * 1000) { location.reload(); return; }
  const viejo = !estado.ultimaAct || Date.now() - estado.ultimaAct > 3 * 60 * 1000;
  if (viejo && estado.ultimaAct) avisarDatosViejos();
  // Al volver a la página con datos de más de 1 min, se pide ya (sin esperar 15 s).
  const pasado = estado.ultimaAct && Date.now() - estado.ultimaAct > 60 * 1000;
  if ((forzar || viejo) && (pasado || Date.now() - ultimoIntento > 15000)) {
    ultimoIntento = Date.now();
    if (estado.vista === "general") actualizarGeneral(); else cargarMeteo();
    actualizarPronostico();
  }
}
async function actualizarPronostico() {
  try { estado.pronostico = await pedir("/pronostico"); } catch (e) { estado.pronostico = null; }
  pintarDias(); pintarTormenta();
}

function programar() {
  Object.values(estado.tiempos).forEach(clearInterval);
  estado.tiempos = {};
  if (document.hidden) return;   // nadie mira: no se pide nada
  if (estado.vista === "general") {
    estado.tiempos.resumen = setInterval(actualizarGeneral, MIN_RESUMEN);
    estado.tiempos.pron = setInterval(actualizarPronostico, MIN_PRONOSTICO);
  } else {
    estado.tiempos.meteo = setInterval(cargarMeteo, MIN_METEO);
  }
}

function elegirLocalidad(id) {
  estado.localidad = id; guardar("climaar_localidad", id);
  $("localidad").value = id;
  pintarTormenta(); pintarLocalidades(); pintarMapa(); pintarListaTormentas();
  pintarTiempo(); pintarVivo(); pintarDias();
}

function cambiarVista(v) {
  estado.vista = v;
  $("general").classList.toggle("oculto", v !== "general");
  $("meteo").classList.toggle("oculto", v !== "meteo");
  $("tabGeneral").setAttribute("aria-selected", String(v === "general"));
  $("tabMeteo").setAttribute("aria-selected", String(v === "meteo"));
  if (v === "meteo") { cargarMeteo(); if (sat.m) setTimeout(() => sat.m.invalidateSize(), 50); }
  else { actualizarGeneral(); if (mapa.m) setTimeout(() => mapa.m.invalidateSize(), 50); }
  programar();
}

$("localidad").addEventListener("change", e => elegirLocalidad(e.target.value));
document.querySelectorAll(".vistas button").forEach(b => b.addEventListener("click", () => cambiarVista(b.dataset.vista)));
animRadar = crearAnimador({
  boton: $("animar"), botonUltimo: $("ultimo"), textoBoton: "Animar",
  cargar: async () => {
    const s = await pedir("/secuencia");
    // Misma imagen limpia que el mapa, no la cruda del radar.
    return (s.frames || []).filter(f => f.timestamp).map(f => ({
      ruta: "/radar/mapa/" + f.timestamp, clave: f.timestamp, url: urlImagen("/radar/mapa/" + f.timestamp, f.timestamp), hora: isoDeClave(f.timestamp)
    }));
  },
  poner: f => ponerImagenRadar(f.ruta, f.clave),
  rotulo: t => { $("radarHora").textContent = t; },
  alVolver: () => { estado.frameMostrado = null; pintarMapa(); }
});
// Barra de tiempo del satélite (02/12/2026): reproducir, pausa, imagen anterior y siguiente,
// velocidad y "Último" (vuelve a la última imagen y queda en vivo).
function armarBarra() {
  const n = sat.frames.length, b = $("satBarra");
  b.max = Math.max(0, n - 1);
  if (sat.enVivo) b.value = n - 1;
  // Todas las horas si entran (hasta 7); si no, la primera, la del medio y la última.
  const marcas = n <= 7 ? [...Array(n).keys()] : [0, Math.floor((n - 1) / 2), n - 1];
  $("satMarcas").innerHTML = marcas.map(k => `<span style="left:${n > 1 ? k / (n - 1) * 100 : 0}%">${esc(horaLocal(sat.frames[k].hora))}</span>`).join("");
}

function mostrarImagen(k) {
  const f = sat.frames[k];
  if (!f) return;
  sat.k = k;
  sat.enVivo = k === sat.frames.length - 1 && !sat.reloj;
  sat.mostradaSeg = f.seg;
  $("satBarra").value = k;
  ponerNubes(f.ruta, f.clave);
  pintarRayos(f.seg);
  radarSobreSatelite(f.seg);
  pedirRadarPunto();
  const n = rayosHasta(sat.finRayos).reduce((s, r) => s + (num(r[3]) || 1), 0);
  $("satHora").textContent = `Imagen del satélite de las ${horaLocal(f.hora)}` + (sat.reloj ? " · reproduciendo" : sat.enVivo ? " · la última" : "") + ` · ${n ? n + " rayos en sus 10 min" : "sin rayos en sus 10 min"}`;
}

function pausar() {
  if (sat.reloj) clearInterval(sat.reloj);
  sat.reloj = null;
  $("satPlay").textContent = "▶";
  $("satPlay").setAttribute("aria-label", "Reproducir");
}

async function reproducir() {
  if (sat.reloj) { pausar(); mostrarImagen(sat.k); return; }
  if (!sat.frames.length) return;
  if (!sat.framesRadar) await cargarFramesRadarSat();
  // Se precargan las imágenes del modo que se ve, así la animación no salta.
  sat.frames.forEach(f => { const im = new Image(); im.src = urlImagen(rutaNubes(f.ruta), f.clave); });
  $("satPlay").textContent = "⏸";
  $("satPlay").setAttribute("aria-label", "Pausa");
  sat.reloj = setInterval(() => mostrarImagen((sat.k + 1) % sat.frames.length), 900 / sat.vel);
  mostrarImagen(sat.k >= sat.frames.length - 1 ? 0 : sat.k + 1);
}

$("satPlay").addEventListener("click", reproducir);
$("satAtras").addEventListener("click", async () => { pausar(); if (!sat.framesRadar) await cargarFramesRadarSat(); mostrarImagen(Math.max(0, sat.k - 1)); });
$("satAdelante").addEventListener("click", async () => { pausar(); if (!sat.framesRadar) await cargarFramesRadarSat(); mostrarImagen(Math.min(sat.frames.length - 1, sat.k + 1)); });
$("satBarra").addEventListener("input", async e => { pausar(); if (!sat.framesRadar) await cargarFramesRadarSat(); mostrarImagen(Number(e.target.value)); });
$("satVel").addEventListener("click", () => {
  sat.vel = sat.vel === 1 ? 2 : sat.vel === 2 ? 0.5 : 1;
  $("satVel").textContent = (sat.vel === 0.5 ? "½" : sat.vel) + "×";
  if (sat.reloj) { pausar(); reproducir(); }
});
$("ultimoSat").addEventListener("click", () => { pausar(); sat.enVivo = true; sat.mostrada = null; cargarSatelite(); });
document.querySelectorAll(".modo[data-modo]").forEach(b => b.addEventListener("click", () => elegirModo(b.dataset.modo)));
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refrescarSiViejo(true);
  programar();
});
window.addEventListener("pageshow", () => refrescarSiViejo(true));
window.addEventListener("focus", () => refrescarSiViejo(false));
window.addEventListener("online", () => refrescarSiViejo(true));
setInterval(() => refrescarSiViejo(false), 30000);

actualizarGeneral();
actualizarPronostico();
programar();
}
