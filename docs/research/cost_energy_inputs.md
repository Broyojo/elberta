<!-- Research compiled 2026-10-14 by a research subagent with web search; [S]=sourced [D]=derived [E]=estimate -->
# Edge-LLM SoC cost and energy inputs (research as of 2026-10-14)

**How to read this:**
- **[S]** means the number is sourced. **[D]** means I derived it arithmetically from sourced numbers. **[E]** means it is my estimate or extrapolation.
- Foundry and DRAM contract prices are under NDA, so every wafer and contract price below is an analyst or press estimate.
- I could not confirm several items. They are listed under "Not confirmed" at the end.

---

## 1. Wafer prices (300 mm) and defect density

| Node | Range found | **Pick for the model** | Sources |
|---|---|---|---|
| TSMC N28 | $2,550–3,450 | **$3,000** | [S] Silicon Analysts table, updated Sep 2026 (28nm row dated 2024): https://siliconanalysts.com/data/wafer-pricing |
| TSMC N22 (22ULP/ULL) | no direct quote | **$3,100** [E] (N28 plus about 0–5%) | — |
| TSMC N16/N12 | $5,000–6,000 | **$5,500** | [S] same table (2025 analyst estimates) |
| TSMC N7 | $8,100–10,900 | **$9,500** | [S] same table (SemiWiki/CSET, 2024) |
| TSMC N6 | no direct quote | **$9,500** [E] (priced like N7; cost per die is lower because fewer masks) | — |
| TSMC N5/N4 | $16,000–21,300 | **$18,500** (N4 ≈ N5 +0–5%) | [S] same table. Its average is $18.5k in one section and $20k in another. |
| TSMC N3/N3E | $17,000–27,000 | **$20,000** | [S] https://siliconanalysts.com/guide/tsmc-3nm-cost (Aug 2026: "~$20k since early Aug 2026") |
| TSMC N2 | about $30,000 | $30,000 | [S] https://tech-insider.org/tsmc-2nm-wafer-price-2026/ (2026, citing TrendForce and Tom's Hardware) |
| Samsung 14LPP / SF7–8 / SF5 / SF3 | $4.4k / $8k / $13k / $15k | — | [S] Silicon Analysts table. The 14LPP figure is derived as 0.8× TSMC N16. |
| GlobalFoundries 22FDX/12FDX ; 12LP+ | $3.2k ; $4.2k | — | [S] same table (2026 roundups) |
| SMIC 28/22 ; UMC 28/22 | $2.0k ; $2.8k | — | [S] same table. SMIC pricing is subject to export controls. |

**Price trend:**
- TSMC raised prices on nodes of 5nm and below by roughly 3–10% from January 2026 [S] https://www.trendforce.com/news/2025/12/29/news-tsmc-reportedly-to-raise-sub-3nm-prices-3-10-in-2026-plans-hikes-through-2029/
- Further rises are reported for 2027: +5–10% on 7nm and below, and up to about 10% on 12/16/28nm [S] (Nikkei via Tom's Hardware, mid-2026): https://www.tomshardware.com/tech-industry/semiconductors/tsmc-eyes-price-hikes-of-up-to-25-percent-on-chip-production-services-in-2027-report-claims-plans-to-raise-baseline-prices-by-5-percent-to-10-percent-on-advanced-nodes
- For a 2027–28 production model, add about 5–10% to the picks [E].

**Defect density (D0):**
- N7 reached 0.09 defects/cm² three quarters after high-volume production. N5 was at 0.10–0.11 during its ramp and was heading below 0.10 [S] (TSMC 2020 symposium, via AnandTech, Aug 2020): https://www.anandtech.com/show/16028
- N3's D0 was "on par with N5 at the same stage" [S] (SemiWiki, 2023): https://semiwiki.com/semiconductor-manufacturers/tsmc/328180-tsmc-2023-north-america-technology-symposium-overview-part-5/
- N2's D0 is below N3 at the same stage [S] (Tom's Hardware, 2025).
- Silicon Analysts uses a conservative D0 of 0.14 with the Murphy yield model for N3 die costing [S].
- **Picks [E]** (no public TSMC D0 exists for mature nodes):
  - N28/N22: 0.06
  - N16/N12: 0.07
  - N7/N6: 0.08
  - N5/N4: 0.09
  - N3: 0.10
- Use a negative-binomial yield model with α≈3, and multiply by about 0.97 for parametric yield.
- At D0=0.09, a 100 mm² die yields about 91%.

## 2. Masks, NRE and design cost

**Full mask set:**

| Node | Range | **Pick** | Sources |
|---|---|---|---|
| N28 | $1–3M | **$1.5M** | Silicon Analysts table gives $1M (https://siliconanalysts.com/data/wafer-pricing). Its startup guide gives $1–3M (Mar 1, 2026): https://siliconanalysts.com/analysis/fabless-startup-tapeout-cost-guide. SemiAnalysis says ">$1M" (Jul 24, 2022): https://newsletter.semianalysis.com/p/the-dark-side-of-the-semiconductor |
| N22 | — | **$1.8M** [E] | — |
| N16/N12 | $1.5–5M | **$2.5M** | Silicon Analysts gives $1.8M. An IBS-attributed figure is about $5M. |
| N7/N6 | $3.5–15M | **$8M** (N6 ≈ $7M [E]) | Silicon Analysts gives $3.5M (table) and $5–10M (guide). SemiAnalysis says ">$10M". |
| N5/N4 | $6.5–20M | **$12M** | Silicon Analysts gives $6.5M (table) and $10–20M (guide). |
| N3 | $15–40M | **$25M** | Silicon Analysts gives $15M. SemiAnalysis says "approaching $40M". |

**Shuttles (multi-project wafer, MPW)** [S]:
- 28nm: $50–150k
- 7nm: $100–500k
- (Silicon Analysts guide, Mar 2026)

**Other non-recurring costs per node tier** [S] (same guide):
- IP licences at 7–28nm (DDR/LPDDR PHY, CPU cores, SerDes): $0.5–5M
- IP licences at 3–5nm: $5–20M
- EDA tools: $0.5–2M per year
- Total tape-out NRE: about $5–30M at 7–28nm, and $30–100M+ at 3–5nm

**Full design cost:**
- IBS figures for a complex SoC [S]: 28nm $51M, 16nm $106M, 7nm $258–298M, 5nm $479–542M, 3nm $581–590M.
  - Silicon Analysts series: https://siliconanalysts.com/market-data/nre-design-cost
  - Secondary IBS figures: https://www.vbsemi.com/index.php?id=88822
  - IBS figures are reported to run 50–66% above real-world costs.
- Real-world 7nm AI startup chips cost $50–75M all-in [S] (SemiAnalysis, 2022).
- **Picks for a licensed-IP RISC-V + NPU + LPDDR SoC [E]:**
  - 28/22nm: $15M
  - N12/16: $25M
  - N7/N6: $50M
  - N5/N4: $90M
  - N3: $150M
  - These include masks, IP and roughly 2 years of team cost.

## 3. DRAM prices (2026 AI-driven price surge)

**LPDDR5X contract prices:**
- **Q1 2026:** about $10/GB [S] (secondary reporting of TrendForce/SemiAnalysis, May 2026): https://wccftech.com/mobile-dram-prices-expected-to-increase-by-100-quarter-over-quarter-as-long-term-agreements-now-getting-signed-at-prices-as-high-as-21-gb/
  - In the same report, long-term agreements were capped at $21/GB with a floor of $7.8/GB.
- **Q2 2026:**
  - TrendForce put LPDDR5X average selling prices at +78–83% quarter-on-quarter [S] (May 14, 2026): https://www.trendforce.com/presscenter/news/20260514-13044.html
  - A 12GB LPDDR5X package went from $77.10 to **$145.90** contract, about $12.2/GB [S, unverified] (utmel, Jul 2026, attributed to TrendForce/Sigmaintell).
  - A 16GB MacBook-class part was about $195 contract, about $12.2/GB [D] (https://memory-report.com/compare, Jul 3, 2026).
- **Q3 2026:** mobile DRAM +8–13% QoQ [S] (TrendForce, Aug 3, 2026): https://www.trendforce.com/price/dram/mobileDram_contract
- **Q4 2026:**
  - Conventional DRAM contract +10–15% QoQ [S] (TrendForce, Sep 30, 2026): https://www.trendforce.com/presscenter/news/20260930-13258.html
  - For mobile DRAM it says growth will moderate but "the upward price trend remains firmly in place". Prices are described as entering "high-level consolidation".
  - My estimate: **about $13–15/GB contract for tier-1 buyers** [E].

**Spot prices** (per die from DRAMeXchange, as of 2026-09-09; https://memoryindex.io/lpddr-prices, page accessed Oct 14, 2026) [S]:

| Part | Spot price per die | Per GB [D] | Year on year |
|---|---|---|---|
| LPDDR5X 16Gb (8533) | $29.80 | **$14.9/GB** | +340% |
| LPDDR5 16Gb | $26.25 | $13.1/GB | — |
| LPDDR4X 16Gb | $21.41 | $10.7/GB | — |

- A soldered 16GB LPDDR5X laptop package is about $353, or $22/GB [D] (built up from die price plus package and test).
- Raspberry Pi says LPDDR4 prices have risen about 7× since 2025 [S]: https://www.raspberrypi.com/news/more-memory-driven-price-rises/

**Comparison memory types:**

| Type | Price | Per GB | Sources |
|---|---|---|---|
| DDR5 16Gb spot | $57.46 (Oct 14, 2026); $57.67 average (Sep 24, 2026) | **about $28.7/GB** [D] | [S] memoryindex / DRAMeXchange |
| DDR5 eTT (effectively tested) spot | $25.5 | $12.8/GB | [S] same |
| DDR5 retail kits | — | about $11.7–16/GB | [S] memory-report, buysellram Jul–Aug 2026 |
| GDDR6 spot | 8Gb chip $11.71 (Aug 10, 2026) per one source; ~$7.5/GB (Jul 2026) per another | **pick about $8/GB** | https://www.buysellram.com/blog/ram-market-update/ ; https://capitalandcompute.net/gpu-prices/vram/ |
| GDDR7 | 2GB module about $20 | about $10/GB [D] | [S] https://www.implicator.ai/ram-prices-ease-2028-high-vram-gpus-different-story/ (mid-2026). 2025 baseline was about $3.1–3.75/GB [S] (memory-report). |
| Pre-surge LPDDR5X (sensitivity baseline) | — | about $2.1/GB (2024, iPhone 16 teardown) | [S] memory-report / DigiTimes |

**Picks for the model:**
- Q4 2026 LPDDR5X for a small OEM: **$15/GB base**, $22/GB pessimistic (spot plus packaging), $10/GB optimistic for 2027–28.
- Analysts expect elevated pricing to persist into 2027.

## 4. DRAM interface facts

**LPDDR5X speed grades, widths and capacities:**
- Speed grades in products:
  - 7500 MT/s (Apple M4)
  - 8448–8533 (Snapdragon X Elite, Lunar Lake, M4 Pro)
  - 9600 (SK hynix LPDDR5T; Micron SOCAMM2 9600, sampling Oct 2025 [S]: https://www.guru3d.com/story/micron-samples-192gb-socamm2-memory-with-9600mt-s-speed/)
  - 10,667 (Samsung, announced Apr 2024 [S], with 32 GB per package: https://news.samsung.com/global/samsung-develops-industrys-fastest-10-7gbps-lpddr5x-dram-optimized-for-ai-applications)
- Bandwidth for a 64-bit interface [D]: 7500 → 60 GB/s, 8533 → 68.3, 9600 → 76.8, 10,667 → 85.3 GB/s. A 128-bit interface doubles these.
- Each LPDDR5X channel is x16. Packages are typically x32 (2 channels) or x64 (4 channels); Apple uses x128 [E/common knowledge].
- Package capacities run 4–32 GB using 12, 16, 24 or 32 Gb dies. Micron's first monolithic 32Gb LPDDR5X die was announced in Mar 2026 [S].
- Concrete example: Framework builds 128 GB on a 256-bit bus from **eight 128 Gbit (16 GB) packages**, which implies x32 per package [S/D]: https://www.notebookcheck.net/Framework-Desktop-now-cost-up-to-460-more-due-to-RAM-shortage.1203235.0.html

**LPDDR6:**
- JEDEC published JESD209-6 on **Jul 9, 2025** [S]: https://www.jedec.org/node/9557
  - Each channel is x24, made of 2 sub-channels of 12 bits.
  - Access granularity is 32 bytes.
  - Device density is 4–64 Gb.
- CXMT announced **mass production at 12.8 Gbps on Aug 29, 2026**, with the Xiaomi 18 Fold expected as the first device [S]: https://en.fnnews.com/news/202608301833164742
- Samsung showed a 12.8 Gbps part (ISSCC 2026). SK hynix targets 14.4 Gbps, with mass production in H2 2026 and devices in early 2027 [S]: https://www.guru3d.com/story/sk-hynix-prepares-144-gbps-lpddr6-memory-for-mass-production/
- I found no LPDDR6 pricing. Treat it as a 2027+ option.

**Energy per bit:**

| Data point | Value | Source |
|---|---|---|
| NVIDIA Grace LPDDR5X memory subsystem | about 15–16 W for 500 GB/s, which is **about 3.75–4 pJ/bit** [D] | [S] https://developer.nvidia.com/blog/nvidia-grace-cpu-delivers-high-bandwidth-and-efficiency-for-modern-data-centers/ |
| HBM3 read | 4.2 pJ/bit | [S] arXiv 2508.06978 (Aug 2025) |
| DDR5-7200 read | 9.2 pJ/bit | [S] same paper |
| LPDDR5X, both sides of the link | 10 pJ/bit | [S] arXiv 2411.17309 (Nov 2024, Snapdragon 8 Gen 3 model; conservative) |
| LPDDR5, both sides of the link | 20 pJ/bit | [S] same paper |
| LPDDR5 DRAM I/O (ISSCC 2020, 8.5 Gb/s) | transmit 0.45 pJ/bit, receive 0.38 pJ/bit | [S] |

- **Pick: total LPDDR5X access energy (DRAM core + I/O + SoC PHY + controller) of 5 pJ/bit, range 4–7.** Split it as about 3.75 pJ/bit DRAM side and about 1.0–1.5 pJ/bit PHY plus controller [E].
- At 5 pJ/bit, streaming 4.5 GB of weights per token (an 8B model at 4-bit) costs **about 0.18 J/token from DRAM alone** [D].

**PHY + controller area:**

| Chip | Interface | Area | Source |
|---|---|---|---|
| Apple M2 (N5P) | 128-bit LPDDR5-6400 | about **14 mm²** (≈7 mm² per 64 bits) | [S] SemiAnalysis, Jun 2022: https://newsletter.semianalysis.com/p/apple-m2-die-shot-and-architecture |
| Apple M1 | 128-bit LPDDR4X | 8.1 mm² | [S] same |
| Apple A15 | 64-bit LPDDR4X | 4.3 mm² | [S] same |
| GlobalFoundries 12LP+ test chip | 32-bit LPDDR4X PHY | **2.89 mm²**, limited by bump count | [S] arXiv 2503.11654 (RISC-V Summit 2024) |

- The PHY on that 12LP+ chip draws about 160 mW at 4266 MT/s, which works out to **about 1.2 pJ/bit** [D].
- A separate estimate puts the shoreline at about 2.5 mm per LPDDR5X channel [S] (arXiv 2412.15246).
- **Picks [E]:**
  - Per 64-bit LPDDR5X: about 6–7 mm² at N5/N4, about 7–8 mm² at N7/N6, about 9–10 mm² at N12–N28.
  - PHY area barely shrinks with node because it is analog- and bump-limited.
  - PHY power is about 1–1.5 pJ/bit × bandwidth, or **about 1.1–1.6 W for 128-bit at 8533 MT/s** at full bandwidth.

## 5. Packaging, test and board BOM

**Packaging and test:**
- Standard flip-chip BGA (FCBGA): $5–20 per unit, about $8 typical. Fan-out wafer-level packaging: $10–30 [S] (Silicon Analysts guide, Mar 2026).
- One substrate maker's FCBGA substrate average price was RMB 113.5 in FY2025, about $16 [S/D]. The same prospectus's FCCSP figure (about RMB 1.1) looks per-strip or anomalous. Source: HKEX prospectus, Jun 2026: https://www1.hkexnews.hk/app/sehk/2026/108620/a133775/sehk26060800946.pdf
- ABF and BT substrate prices are expected to keep rising through 2027 [S].
- Test runs $50–500 per tester-hour, about $4 per unit at nominal test time [S] (older Embedded.com article).
- **Picks for a 50–150 mm² FCBGA [E]:** package plus assembly $5–7, wafer sort plus final test $2–3. **Total about $8.5 per unit.**

**Board BOM excluding SoC and DRAM** (SBC-class, 8–10 layer PCB) [E]:

| Item | Cost |
|---|---|
| PCB | $3–6 |
| Multi-rail power-management IC (PMIC) | $1.5–4 |
| Passives and inductors | $2–4 |
| 64–128 GB eMMC/UFS storage (NAND also inflated) | $8–20 |
| Wi-Fi/Bluetooth module | $4–8 |
| Ethernet PHY | $1–2 |
| Connectors | $3–6 |
| Assembly and test | $2–4 |
| Thermal solution | $2–5 |
| **Total, bare board** | **≈ $30–45** |
| Enclosure plus power supply | add $8–18 |

- Pick **$40 bare board**, and 1.4–2× from BOM to retail.
- Anchors:
  - The 2014 Raspberry Pi Model B teardown came to $19.83 for materials and manufacturing [S].
  - Pi 5 prices in Oct 2026 are 2GB $77.50, 8GB $175, 16GB $305 [S] (https://www.raspberrypi.com/news/more-memory-driven-price-rises/ ; BGR).
  - The 8GB-to-16GB step implies about $16/GB for LPDDR4X at retail [D].

## 6. Energy per operation and density by node

**Horowitz, ISSCC 2014, 45 nm at 0.9 V** [S] (https://pages.cs.wisc.edu/~markhill/restricted/isscc2014_horowitz_power_scaling.pdf):
- Integer add: 8-bit 0.03 pJ, 32-bit 0.1 pJ
- Integer multiply: 8-bit 0.2 pJ, 32-bit 3.1 pJ
- Floating point: FP16 add 0.4 pJ, FP16 multiply 1.1 pJ, FP32 add 0.9 pJ, FP32 multiply 3.7 pJ
- SRAM 64-bit read: 8 KB 10 pJ (0.16 pJ/bit), 32 KB 20 pJ, 1 MB 100 pJ (1.6 pJ/bit)
- DRAM: 1.3–2.6 nJ per 64 bits
- Area: 8-bit multiplier about 282 µm², 32-bit multiplier about 3,495 µm², FP16 multiplier about 1,640 µm² (from memory of the paper's table; that figure did not extract in text).

**Scaled table (mlsysbook appendix, add / multiply in pJ)** [S] (https://mlsysbook.ai/vol1/backmatter/appendix_assumptions.html):

| Format | 7 nm | 5 nm | 3 nm |
|---|---|---|---|
| INT8 | 0.03 / 0.20 | 0.02 / 0.13 | — |
| INT4 | 0.010 / 0.060 | 0.006 / 0.039 | — |
| FP16 | 0.20 / 0.45 | 0.13 / 0.29 | 0.08 / 0.19 |

- Caveat: its 7nm INT8 values equal Horowitz's 45nm values, which looks un-scaled. Treat this table as an upper bound.

**Measured silicon:**
- A 4 nm mobile NPU (Samsung 8k-MAC, JSSC Jan 2023) measured **11.59 TOPS/W INT8**, about **173 fJ/MAC system-level** including SRAM and control [D]. It also measured 4.26 TFLOPS/W FP16: https://ieeexplore.ieee.org/document/9916240
- A 5 nm digital compute-in-memory macro (ISSCC 2022) measured 254 TOPS/W, about 8 fJ/MAC at macro level [S] (https://www.mdpi.com/2079-9292/13/15/2988).
- Bill Dally (GTC 2026) said an NVFP4 MAC is **about 10 fJ**, an SRAM read is "about 10 fJ", and an HBM4 read is 3–4 pJ/bit [S, secondhand] (https://eu.36kr.com/en/p/4002393085071497).

**Picks [E]:**

| Quantity | N28 | N7/N6 | N5/N4 |
|---|---|---|---|
| INT8 MAC (datapath only) | 100 fJ | 40 | 30 |
| INT4 MAC | 35 | 14 | 10 |
| FP16 MAC | 600 | 250 | 180 |
| Effective NPU INT8 (incl. local SRAM and control) | 400–600 fJ | 150–250 | 120–180 |
| SRAM read, 32–64 KB bank | 0.06 pJ/bit | 0.025 | 0.02 |
| SRAM read, MB-scale (incl. wires) | 0.3 pJ/bit | 0.12 | 0.10 |

- **Scaling a 28 nm result to newer nodes [E]:** multiply energy by about 0.2 for N7/N6, about 0.12 for N5/N4, and about 0.09 for N3.
  - This is built from TSMC's iso-speed power claims: 16FF+ → N7 −55–60%, N7 → N5 −30%, N5 → N3 −25–30% [S] (WikiChip/Guru3D 2019–20). For 28 → 16 I assumed about −55% [E].
  - SRAM and I/O scale worse than logic.

**Logic density (MTr/mm²):**

| Node | Density | Source |
|---|---|---|
| N28 | about 15 raw [D] (from 3,900 kgate/mm²); about 10–12 realised [E] | https://pr.tsmc.com/english/news/1556 |
| N16 | 28.9 | [S] WikiChip estimate |
| N7 | 91–96 HD; about 67 HP | [S] |
| N6 | about 1.18× N7 ≈ 110 | [E/TSMC claim] |
| N5 | 171 theoretical; 134 realised (Apple A14) | [S] https://www.angstronomics.com/p/the-truth-of-tsmc-5nm |
| N4P | +6% vs N5 | [S] |
| N3E | about 1.6× N5 logic, ≈ 180–220 | [S] WikiChip |

**SRAM high-density bitcell (µm²):**

| Node | Bitcell | Source |
|---|---|---|
| N28 | 0.127 | [S] TSMC 2009 |
| N16 | 0.07 | [S] IEDM 2013, https://sst.semiconductor-digest.com/?p=52617 |
| N7/N6 | 0.027 | [S] |
| N5 | 0.021 | [S] |
| N3E | 0.021 (no shrink) | [S] https://fuse.wikichip.org/?p=7343 |
| N2 | 0.0175 (38 Mb/mm²) | [S] |

- Practical macro density is about 65% of raw bitcell density (N5 macro ≈ 31.8 Mb/mm²) [S/D].
- That gives macro densities of about 5 (N28), 9 (N16), 24 (N7) and 32 (N5/N3E) Mb/mm² [D/E].

## 7. Reference edge-LLM performance (7–8B models, 4-bit unless noted)

| Platform | Memory bandwidth | Decode tok/s | Prefill tok/s | Power | Price (Oct 2026) | Sources |
|---|---|---|---|---|---|---|
| Apple M4 (10-core GPU) | 120 GB/s | 24.1 (Llama-2-7B Q4_0) | 221 (512-token prompt) | about 20–30 W system [S, secondary] | Mac mini $599 at launch; reportedly $799 since May 2026 (unverified) | llama.cpp #4167: https://github.com/ggml-org/llama.cpp/discussions/4167 |
| Apple M4 Pro (20-core GPU) | 273 GB/s | 50.7 | 440 | about 30–65 W [S, secondary] | $1,399–1,599 | same |
| Apple M4 Max (40-core GPU) | 546 GB/s | 83.1 | 886 | — | — | same |
| Snapdragon X Elite | 135 GB/s | CPU 24.8 (Llama-2-7B Q4_0); NPU 4.4–11.3 (Llama-3-8B, 4-bit weights / 16-bit activations) | CPU 178; NPU about 560–620 [D from 4,096-token time-to-first-token] | 23–80 W TDP class | laptops | #8336 (Dec 2024); https://huggingface.co/qualcomm/Llama-v3-8B-Instruct |
| Snapdragon X2 Elite (NPU) | not checked | 22.2 | about 930 [D] | — | — | Qualcomm Hugging Face card |
| Snapdragon 8 Elite (NPU) | 84.8 GB/s | 13.7–15.0 | about 990 [D] | about 5–8 W [E] | phone | same card |
| Snapdragon 8 Elite Gen 5 (NPU) | not checked | 15.1 | about 1,250 [D] | — | — | same card |
| Snapdragon 8 Gen 3 | 76.8 GB/s | about 12–13 [E, scaled by bandwidth from 8 Elite] | — | — | — | current card has no 8 Gen 3 entry |
| Jetson Orin Nano Super | 102 GB/s | 19.1 (Llama-3.1-8B INT4, MLC engine); 21.8 (Qwen2.5-7B) | n/a | 7–25 W | **$399** (was $249) | https://jetson-ai-lab.com/benchmarks.html ; price rise: https://www.cnx-software.com/2026/07/22/nvidia-increases-the-price-of-jetson-modules-and-devkits-by-up-to-101/ |
| Jetson AGX Orin 64GB | 204.8 GB/s | about 35–40 [E, scaled by bandwidth; no current official number] | — | 15–60 W | dev kit **$3,499** (was $1,999) | same |
| Jetson AGX Thor | 273 GB/s | 41.3 at 1 concurrent request; 150.8 at 8 (Llama-3.1-8B, vLLM, 2048 in / 128 out) | n/a | 40–130 W | **$5,499** (was $3,499) | https://developer.nvidia.com/embedded/jetson-nano-dl-inference-benchmarks |
| AMD Ryzen AI Max+ 395 (Strix Halo) | 256 GB/s | 47.3 (Llama-2-7B Q4_K_M) | 1,074 (512-token prompt) | 45–120 W | Framework 128GB $2,459 (Jan 2026); a $3,449 report from Sep 2026 is unverified | https://github.com/visorcraft/strix-halo-llm-perf (2026) |
| Rockchip RK3588 NPU (RKLLM, 8-bit weights and activations) | about 34 GB/s peak | 6B model: 4.98; 7–8B about 3.5–4.3 [E] | about 95 [D] (128 tokens in 1.35 s) | about 5–10 W | about $100–200 board [E] | https://github.com/airockchip/rknn-llm/blob/main/benchmark.md |
| Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H) | Pi 17 GB/s; HAT 8 GB LPDDR4X, bandwidth not published | 7–8B not supported. Llama-3.2-3B 2.66; Qwen2-1.5B 8.25 (Pi CPU alone: 12.5) | n/a | 7.1 W whole system | HAT about $200 (was $130) + Pi 8GB $175 | https://computingforgeeks.com/edge-llm-jetson-orin-vs-ai-hat-2-vs-hailo-10h/ (Oct 13, 2026) |
| Intel Lunar Lake (Core Ultra 7 258V) | 136.5 GB/s | about 19.4 (Zephyr-7B INT4, OpenVINO, device probably the iGPU); NPU 6.1 (DeepSeek-R1-Distill-Llama-8B INT4) | about 2,200 [D] (1,024 tokens in 461 ms) | 17–37 W | laptops | https://docs.openvino.ai/2025/_static/benchmarks_files/llm_models_7-258V.csv (OpenVINO 2025.3, Sep 2025) |

**Useful derived rules [D/E]:**
- GPU and CPU decode typically reaches 60–75% of peak memory bandwidth. For example, M4 Pro: 50.7 tok/s × 3.6 GB ÷ 273 GB/s ≈ 67%.
- Today's NPUs reach only about 25–50% of peak bandwidth.
- Approximate energy per token at batch 1:

| Platform | J/token |
|---|---|
| M4 Pro | about 0.8 |
| Orin Nano Super | ≤1.3 |
| Thor | about 2.4 |
| Pi + Hailo (3B model) | about 2.7 |

## 8. Electricity

- **US residential average is 18.2 ¢/kWh for 2026 and 18.7 ¢/kWh for 2027** [S] (EIA Short-Term Energy Outlook, released Oct 6, 2026): https://www.eia.gov/outlooks/steo/report/elec_coal_renew.php
- Conversion at 18.2 ¢/kWh [D]: **$ per million tokens = 0.0506 × (J/token)**.
- Electricity is negligible next to hardware amortisation unless the device runs near 24/7.

## Not confirmed

- **TrendForce LPDDR5X $/GB:** no primary source gives a per-GB contract price. The 12GB = $145.90 figure is secondary, and Q4 2026 is my extrapolation.
- **LPDDR6 pricing:** none found.
- **LPDDR5X pJ/bit:** no primary source. The 5 pJ/bit pick comes from NVIDIA's Grace wattage plus my PHY estimate.
- **PHY area below N5:** the only data points are Apple die shots (2022) and one GlobalFoundries 12nm paper.
- **Packaging, test and board BOM:** these are generic ranges, not quotes.
- **Several performance rows are estimates:** AGX Orin, Snapdragon 8 Gen 3, RK3588 at 7–8B, and Mac mini pricing.
- **Strix Halo energy:** I found no measured Strix Halo J/token.
- **Cross-platform comparability:** benchmarks mix engines (llama.cpp, MLC, vLLM, Genie, OpenVINO) and models (Llama-2-7B, Llama-3-8B), so they are not strictly comparable.
