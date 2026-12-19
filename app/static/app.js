// Front-end do provador. Coloco todo texto vindo da API via textContent (sem innerHTML) para evitar XSS.
(function () {
  "use strict";

  const MEDIDAS = ["pescoco_cm", "torax_cm", "comprimento_cm", "altura_cm", "peso_kg"];
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, texto) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (texto !== undefined) n.textContent = texto;
    return n;
  };

  let racas = [];

  async function getJSON(url, opts) {
    const r = await fetch(url, opts);
    const corpo = await r.json().catch(() => ({}));
    if (!r.ok) {
      const det = Array.isArray(corpo.detalhes) ? " " + corpo.detalhes.join(" ") : "";
      throw new Error((corpo.erro || "Erro na requisição.") + det);
    }
    return corpo;
  }

  async function iniciar() {
    try {
      const [listaRacas, prods] = await Promise.all([getJSON("/api/racas"), getJSON("/api/produtos")]);
      racas = listaRacas;
      montarRacas();
      montarProdutos(prods.produtos);
    } catch (e) {
      $("erro").textContent = "Não foi possível carregar os dados: " + e.message;
    }
  }

  function montarRacas() {
    const sel = $("raca");
    sel.replaceChildren(el("option", null, "Selecione a raça"));
    sel.firstChild.value = "";
    racas.forEach((r, i) => {
      const o = el("option", null, r.raca_pt);
      o.value = String(i);
      sel.appendChild(o);
    });
    sel.addEventListener("change", preencherMedidas);
  }

  function montarProdutos(produtos) {
    const box = $("lista-produtos");
    produtos.forEach((p, i) => {
      const lab = el("label", "chip");
      const inp = document.createElement("input");
      inp.type = "radio"; inp.name = "produto"; inp.value = p.id;
      if (i === 0) inp.checked = true;
      lab.append(inp, el("span", null, p.nome));
      box.appendChild(lab);
    });
  }

  function preencherMedidas() {
    const r = racas[Number($("raca").value)];
    if (!r) { $("faixa-raca").textContent = ""; return; }
    MEDIDAS.forEach((m) => {
      const inp = $(m);
      inp.value = r.medias[m];
      inp.classList.remove("ajustado");
    });
    const f = r.faixas;
    $("faixa-raca").textContent =
      `Faixa típica da raça: pescoço ${f.pescoco_cm[0]}–${f.pescoco_cm[1]} cm · tórax ${f.torax_cm[0]}–${f.torax_cm[1]} cm · peso ${f.peso_kg[0]}–${f.peso_kg[1]} kg. Ajuste se o seu cão for diferente.`;
  }

  MEDIDAS.forEach((m) => $(m).addEventListener("input", (ev) => ev.target.classList.add("ajustado")));

  function lerFormulario() {
    const produto = document.querySelector('input[name="produto"]:checked');
    const dados = { tipo_produto: produto ? produto.value : "" };
    const faltando = [];
    MEDIDAS.forEach((m) => {
      const inp = $(m);
      const v = Number(inp.value);
      if (inp.value === "" || !Number.isFinite(v) || !inp.checkValidity()) faltando.push(inp.closest("label").firstElementChild.textContent);
      dados[m] = v;
    });
    if (!dados.tipo_produto) faltando.push("Produto");
    const r = racas[Number($("raca").value)];
    if ($("raca").value !== "" && r) dados.raca = r.raca;
    return { dados, faltando };
  }

  $("form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    $("erro").textContent = "";
    const { dados, faltando } = lerFormulario();
    if (faltando.length) {
      $("erro").textContent = "Confira: " + faltando.join(", ") + ".";
      return;
    }
    const botao = $("botao");
    botao.disabled = true; botao.textContent = "Calculando…";
    try {
      const res = await getJSON("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(dados),
      });
      mostrar(res);
    } catch (e) {
      $("erro").textContent = e.message;
    } finally {
      botao.disabled = false; botao.textContent = "Recomendar tamanho";
    }
  });

  function mostrar(res) {
    $("resultado").hidden = false;
    $("r-produto").textContent = res.produto;
    const selo = $("r-tamanho");
    selo.textContent = res.tamanho_recomendado;
    selo.parentElement.style.animation = "none"; void selo.parentElement.offsetWidth; selo.parentElement.style.animation = "";

    const pct = Math.round(res.confianca * 100);
    $("r-confianca").textContent = pct + "%";
    requestAnimationFrame(() => { $("r-barra").style.width = pct + "%"; });

    const aviso = $("r-aviso");
    const regra = res.regra_negocio;
    const avisos = [];
    if (regra.encaixe === "aproximado") avisos.push("As medidas informadas ficam entre as faixas da tabela: nenhum tamanho acomoda todas com folga, então indicamos o mais próximo. Vale medir o cão antes de comprar.");
    if (!regra.concorda_com_modelo) avisos.push(`A tabela oficial com +${res.folga_cm} cm indica ${regra.tamanho}; o modelo indicou ${res.tamanho_recomendado}. Confira as faixas abaixo.`);
    if (pct < 60) avisos.push("Confiança baixa: o cão está na fronteira entre tamanhos.");
    aviso.hidden = avisos.length === 0;
    aviso.textContent = avisos.join(" ");

    const ul = $("r-faixas");
    ul.replaceChildren();
    res.faixas_do_tamanho.forEach((f) => {
      const li = el("li");
      const fixo = f.medida.toLowerCase().includes("fixo");
      li.append(el("span", null, f.medida), el("strong", null, fixo ? `até ${fmt(f.max)} cm` : `${fmt(f.min)}–${fmt(f.max)} cm`));
      ul.appendChild(li);
    });

    const box = $("r-probs");
    box.replaceChildren();
    Object.entries(res.probabilidades).forEach(([tam, p]) => {
      const d = el("div", "prob" + (tam === res.tamanho_recomendado ? " ativo" : ""));
      const col = el("div", "col");
      col.style.height = Math.max(3, Math.round(p * 80)) + "px";
      d.append(el("span", null, Math.round(p * 100) + "%"), col, el("b", null, tam));
      box.appendChild(d);
    });
    $("r-folga").textContent = `+${res.folga_cm} cm`;

    // Comparativo com a tabela por raça usada hoje no zeedog.com.br
    const ref = res.referencia_site_zeedog;
    const status = $("c-status");
    $("c-app").textContent = res.tamanho_recomendado;
    $("c-site").textContent = ref ? ref.tamanho : "–";
    status.className = "c-status" + (ref ? (ref.concorda_com_app ? " igual" : " diferente") : "");
    status.textContent = !ref
      ? "O site não tem indicação para esta raça/produto."
      : ref.concorda_com_app ? "Mesmo tamanho que o site indica." : "Tamanho diferente do indicado no site.";
    if (window.innerWidth < 860) $("resultado").scrollIntoView({ behavior: "smooth" });
  }

  const fmt = (n) => String(n).replace(".", ",");

  iniciar();
})();
