# Destillation med fem skogsklasser — TESSERA f5

IM-023, 2026-11-17, task 0175. **Beslut (Tobias):**

- Destillationen görs om med fem skogsklasser. Barrblandskog (NMD 113,
  klass 28) förfinas mot NFI-provytorna precis som tallskog, granskog,
  lövskog och blandskog, i stället för att NMD 113:s yta läggs ovanpå
  huvudets val, som i main (`retrain_barrblandskog.md`).
- 113 och 114 hanteras lika. Lövblandad barrskog (114) stannar i blandskog
  (klass 4), som huvudet redan förfinar. Ingen egen klass.
- Sanningen är utvärderingens förregistrerade regel
  (`imint/eval/nfi_amendment.derive_barrblandskog`), så huvudet lär sig den
  sanning det poängsätts mot.
- Contorta räknas som tall, som i utvärderingen. Känsligheten för contorta
  utvärderas senare.
- TESSERA tränas om på de nya etiketterna, inte Prithvi. Prithvi-kedjan är
  pausad.
- Körningen sker på en 2080 Ti (ICE har ingen H100).
- Ingen ny kontrollkörning. Jämförelsen görs mot de befintliga
  `im023_control` och main.

## Sanningen

`scripts/nfi_truth_f5.py derive` bygger en kopia av provyteindexet med
kolumnen `nfi_forest_f5`:

1. Först sanning v1 (`derive_nfi_forest_class`). Har barr eller löv minst
   0,7 av virkesförrådet blir ytan tall eller gran (efter vilket som har
   störst volym) respektive lövskog. Annars blir den blandskog. Trädlösa
   ytor får -1.
2. Därefter blir en v1-barryta där varken tall (tall + contorta) eller gran
   når 0,7 av barrvolymen barrblandskog (28).

Bara klass 28 flyttar. Tall och gran blir därmed smalare än i v1: de kräver
nu 0,7 av barrvolymen i stället för att bara ha störst volym. Klasserna 3
och 4 och de trädlösa ytorna är oförändrade.

## Kedjan (`k8s/im023/f5/distill-f5-job.yaml`, 2080 Ti)

Kedjan är R4:s TESSERA-destillation (`k8s/ladder/distill-tessera-job.yaml`)
med samma rung-2-checkpoint, provyteindex, pinnade provytor och kohort. Ett
test håller varje steg mot R4:s, med bara de planerade avvikelserna.

0. Klarsignalen `_GATE_OK` tas bort innan något körs.
1. Sanningen härleds i en kopia av indexet.
2. Egenskaperna extraheras med `--truth-col nfi_forest_f5`. `same-plots`
   vägrar fortsätta om de inte täcker exakt R4-huvudets provytor. Nyckeln
   är `(tile_name, TractID, PlotID)`, samma som de pinnade provytornas. Den
   frysta NFI-holdouten utesluter varje plot-år i R4:s egenskapsfil, så
   huvudet förblir disjunkt från den. Båda stegen vägrar också om
   provyteindexet eller R4:s egenskapsfil inte längre har den storlek och
   sha256 som frysningens manifest registrerade, eftersom det är de
   bytesen holdouten utesluter.
3. Destillerbarheten beräknas (OOF på de pinnade provytorna), med
   poängsättning i sanningens eget klassrum.
4. Huvudet tränas med klasserna 0–4 och 28.
5. Den täta passagen körs med `--forest-classes 1,2,3,4,28` på
   `/cephfs/nmd2023_labels_b28`, där NMD 113 är 28. En pixel skrivs om där
   både etiketten och huvudet säger en skogstyp. Destilleraren vägrar köra
   om mängden inte är exakt huvudets skogsklasser, eller om kohorten inte är
   exakt `tessera_r2`:s. Det kontrolleras innan första tilen.
6. Huvudet publiceras som `heads/tessera_r2_f5_head.npz`, och `_GATE_OK`
   skrivs sist.

Allt som skrivs hamnar på nya sökvägar. R4:s huvud och provytefiler,
`/cephfs/distill/tessera_r2` och b28-katalogerna läses bara.
Mellanresultaten ligger per körning i `/cephfs/im023/f5_distill/<UTC>/`.

## Träningen (`k8s/im023/f5/train-f5-job.yaml`, 2080 Ti)

`scripts/im023_retrain_f5.py` ger 29 klasser, etiketter från
`/cephfs/distill/tessera_r2_f5`, R4:s flaggor och mains klassvikter
(`b28_class_stats`). Mellan f5 och main skiljer därför bara hur klass 28
märks, och profilen.

**Profilen `2080ti` är en receptskillnad mot main:** FP32 (Turing saknar
BF16), batch 2 (tränaren saknar gradientackumulering, och batch 8 får inte
plats i 11 GB) och 6 workers. Den ingår i det som f5 minus main mäter och
redovisas tillsammans med resultatet.

Preflighten vägrar starta i fem fall:
- `_GATE_OK` saknas;
- någon etikett är skriven av ett annat huvud än det publicerade;
- huvudet har andra klasser än 0–4 och 28;
- kohorten skiljer sig från R4:s;
- en etikett i ett urval av de första 20 filerna är 29 eller högre.

Stämpeln kontrolleras på varje fil. Att varje fil i kohorten finns säkrar
destillerarens grind och kohortjämförelsen.

## Utvärdering

Utvärderingen görs inte här. Att poängsätta f5 mot den frysta NFI-holdouten
kräver ett nytt amendment, eftersom cellistan i `nfi_amendment.py` är låst
till main, control och R4, och Tobias klartecken. Contorta-känsligheten
hör till samma steg. Resultaten hålls privata till publiceringen.

### Tillägg 2, förregistrerat

Godkänt av Tobias 2026-12-05, innan någon av de nya cellerna poängsattes.

**Det som redan är sett.** TESSERA f5 blev klar 2026-11-19, Prithvi f5 och
Prithvi-kontrollen 2026-12-04 och 2026-12-05. Deras valideringsmått är
sedda. De mäts mot varje körnings egna etiketter och säger inget om
sanningen. Tillägg 1:s resultat för main, control och R4 är också kända
(privat post). Inget NFI- eller LUCAS-resultat finns för någon av de tre nya
körningarna. Prithvi-parets läsning förregistrerades 2026-12-02, innan det
tränades (avsnittet "Goda resultat" nedan). Därför ändras inga trösklar,
regler eller populationer från steg 3 i `retrain_barrblandskog.md`. De nya
körningarna läggs till som celler och poängsätts med samma mått.

**Frågorna.**
- Blir klass 28 bättre när den förfinas mot NFI-provytorna, och kostar den
  då de rena tall- och granklasserna mindre än main:s klass 28 gör
  (TESSERA)?
- Ger Prithvi f5 goda resultat enligt det förregistrerade villkoret?

**Tillägget.** Ett nytt tillägg till frysningen från 2026-10-27, med eget
protokoll-id (`nfi-freeze-2026-10-27-amendment-im023-f5-v1`), manifest,
celler och kodpin, uppbyggt som tillägg 1. Tillägg 1:s modul, manifest och
image lämnas orörda.

- **Celler, sex stycken.** Alla inferreras i det nya tillägget med samma kod
  och image, så att ingen jämförelse beror på två körmiljöer. Om main:s,
  control:s och R4:s prediktioner blir identiska med tillägg 1:s redovisas
  det, men det villkorar ingenting. Checkpointens sha256 pinnas av prepare.
  - `im023_f5`: TESSERA f5, 29 klasser,
    `/cephfs/checkpoints/im023/tessera_f5/best_model.pt` (sha256
    `b5f8b3b8…`).
  - `im023_main`, `im023_control` och `r4`: med tillägg 1:s checkpoints.
  - `im023_prithvi_f5`: Prithvi-600M f5, 29 klasser,
    `/cephfs/checkpoints/im023/prithvi600m_f5/best_model.pt`.
  - `im023_prithvi_control`: Prithvi-600M-kontrollen, 28 klasser,
    `/cephfs/checkpoints/im023/prithvi600m_control_ice/best_model.pt`.
- **Sanning:** som i tillägg 1. Moment 3 poängsätts mot sanning v1.
  Moment 5 poängsätts mot v1 plus barrblandskog härledd med
  `derive_barrblandskog` (0,7 av barrvolymen). Det är samma regel som båda
  f5-huvudena tränades mot, på provytor som är disjunkta från holdouten.
- **Prediktorer:**
  - TESSERA: a–d som i steg 3, plus e) TESSERA f5:s hårda huvud, med 28 som
    egen klass, och f) andelsregeln på dess fraktionshuvud.
  - Prithvi-paret: pe) Prithvi f5:s hårda huvud, pf) andelsregeln på dess
    fraktionshuvud, pb) kontrollens hårda huvud och pc) andelsregeln på
    kontrollens fraktionshuvud.

**Läsningar, bestämda innan de nya cellerna poängsätts:**

1. **Moment 3**, frysningens parade rapport med 28 ihopslagen efter
   fraktionshuvudet: alla sex cellerna, med frysningens egna test. Inget
   utslag, som i tillägg 1, utom villkor 3 i läsning 6.
2. **Steg 3:s läsning för barrblandskog, med TESSERA f5 i main:s ställe.**
   Villkor 1: ΔF1 = F1(c) − F1(e) har undre gräns över −0,02. Villkor 2:
   ΔF1 = F1(e) − F1(b) för ren tall eller ren gran har övre gräns under
   −0,02. Gäller båda rekommenderas härledning ur andelar, annars behålls
   klassen.
3. **TESSERA f5 mot main:** ΔF1 = F1(e) − F1(a) för barrblandskog, ren tall
   och ren gran, var och en med ett tvåsidigt 95 %-intervall (2,5 %- och
   97,5 %-kvantilerna) ur samma parade blockbootstrap. Ingen
   Holm-korrektion: en jämförelse gäller en vinst och två en kostnad, och en
   korrektion skulle göra en verklig kostnad svårare att upptäcka.
   - TESSERA f5 är bättre än main på barrblandskog om hela intervallet
     ligger över 0.
   - TESSERA f5 kostar en ren klass om hela intervallet för tall eller gran
     ligger under 0.
   - Intervallen redovisas alltid. Ett intervall som omfattar 0 visar att
     ingen skillnad påvisats, inte att skillnaden saknas.
   - Odefinierade dragningar hanteras som i tillägg 1: intervallet saknas
     och slutsatsen dras inte.
   - Skillnaden mäter etiketterna och 2080 Ti-profilen tillsammans (FP32 och
     batch 2, mot BF16 och batch 8 för main). Ingen kontroll skiljer dem åt
     (Tobias 2026-11-17). Profilen ingår också i jämförelserna mot b och c.
4. **Contorta:** samma beskrivande känslighet som i tillägg 1, för alla sex
   cellerna. Ytor där contorta är minst 30 % av tallvolymen utesluts, i
   moment 3 och 5. Den ger inget utslag.
5. **LUCAS (moment 4)** körs för TESSERA f5 och för Prithvi-paret som i
   tillägg 1. Klass 28 slås ihop till tall eller gran efter
   fraktionshuvudets andelar och redovisas också som en egen kolumn utan
   poäng. Main, control och R4 körs om med samma kod och image, av samma
   skäl som för NFI. LUCAS ger inget utslag.
6. **Prithvi f5, goda resultat:** villkoren i avsnittet "Goda resultat"
   nedan, med e = pe, b = pb och c = pc. Villkor 3 läses i moment 3:s
   parade rapport, Prithvi f5 mot Prithvi-kontrollen. Paret tränades med
   samma recept på H100, så ingen profilskillnad blandas in.

Gränser, SESOI, bootstrap och regeln för odefinierade gränser i läsning 1,
2 och 4 är tillägg 1:s (`AMENDMENT_PROTOCOL`).

**Beslut (Tobias 2026-11-29), för TESSERA-delen:**
- Läsning 3 bygger på statistisk signifikans, med tvåsidigt 95 %-intervall
  och utan Holm. En signifikant minskning för ren tall eller gran räknas som
  en kostnad.
- LUCAS körs för TESSERA f5.
- Moment 1 och 2 (NMD-överensstämmelse och forest5-provet, utanför
  frysningen) körs inte för f5.
- Main, control och R4 inferreras om i det nya tillägget. Tillägg 1:s
  dumpar återanvänds inte.

**Beslut (Tobias 2026-12-05):**
- Prithvi-paret poängsätts i samma tillägg, inte i ett eget.
- Prepare, inferens och poängsättning körs på `ice` (namnrymden
  `mmm-nlp-group`, PVC `imint-data`). TESSERA-cellernas och R4:s
  checkpoints kopieras dit byte-identiskt. Frysningens tiles på `ice`
  verifieras mot frysningens manifest innan något körs; prepare vägrar
  redan om en fryst tile har ändrats eller saknas.
- LUCAS körs även för Prithvi-paret.

**Ordning.** Varje steg tas på Tobias klartecken: kod och tester i en PR,
pin av image och commit, prepare och godkänt manifest, inferens och sist
poängsättning (och LUCAS). Resultaten går till den privata posten.

## Prithvi-600M med fem skogsklasser, på klustret ice

**Beslut (Tobias 2026-12-02):** Prithvi-600M tränas på f5-etiketterna, och
en Prithvi-kontroll med 28 klasser (`prithvi600m_r2`) körs bredvid med samma
recept, som beslutades för Prithvi 2026-11-11. Körningarna görs på
H100-noderna i klustret `ice`, i namnrymden `mmm-nlp-group`.
Foundation-vikterna tas från kopian i `model_cache` där. Att checkpoints och
träningsloggar kan läsas av mmm-nlp-gruppen godtas, men valideringssiffrorna
lämnar inte gruppen före publiceringen.

**Datan på ice.** ICE:s H100-noder finns i klustret `ice`, inte i `icekube`.
Datan som kedjan läser är kopierad till PVC `imint-data` i `mmm-nlp-group`,
med samma sökvägar under `/cephfs`. Kopian verifierades 2026-12-02 mot
källan: antal filer och byte per katalog, plus checksummor på ett urval av
500 tiles. Rung-2-checkpointen `prithvi600m_r2`, provyteindexet och
frysningens manifest kopierades byte-identiskt och kontrollerades mot sina
sha256. Foundation-vikterna fanns redan i `model_cache/hf` och stämmer med
den kända sha256. En H100-smoke av TESSERA f5 gick igenom på ice samma dag.

**Kedjan** är TESSERA f5:s, med Prithvi-600M:

- **Destillationen** (steg 0–6). Rung-2-checkpointen är `prithvi600m_r2`
  med backbone `prithvi_600m` och utan tessera-nyckel. `same-plots`
  jämför mot Prithvis egen provytefil. Kohorten är `distill/prithvi600m_r2`,
  etiketterna skrivs till `distill/prithvi600m_r2_f5` och huvudet till
  `heads/prithvi600m_r2_f5_head.npz`. Sanningen och steg 1, 3, 4 och 6 är
  oförändrade.
- **Träningen** följer Prithvi-receptet från b28-kedjan: batch 2, BF16, 6
  olåsta lager, 4 ramar och fraktionshuvud. f5 har f5:s preflight utan
  tessera-nyckeln, 29 klasser och mains klassvikter. Kontrollen har 28
  klasser på `prithvi600m_r2`. Båda körs på H100 som R4, så profilen
  skiljer sig inte från R4:s recept. Taket är 16 h; R4 tog 9 h 24 min.

Jobbfilerna ligger i `k8s/im023/prithvi600m_f5/` och pinnar en commit som
innehåller f5-koden; Prithvi-jobben för b28 pinnar 59bd048, som saknar den.

**Ordning,** varje steg på Tobias klartecken och med `kubectl --context ice
create --dry-run=server` först: destillation, smoke, sedan f5 och kontroll.
De två fullkörningarna begär tillsammans hela namnrymdens CPU-kvot (32
kärnor), som delas med resten av mmm-nlp-gruppen. Före starten kontrolleras
att kvoten är oanvänd (`kubectl --context ice -n mmm-nlp-group describe
quota`); annars körs de efter varandra. Utvärderingen hör till ett eget
tillägg, som för TESSERA f5.

### Goda resultat, förregistrerat innan något Prithvi-resultat finns

**Beslut (Tobias 2026-12-02):** ger Prithvi f5 goda resultat tränas allt om
med den NFI-förfinade klass 28. Villkoren nedan godkändes av Tobias
2026-12-02, innan Prithvi f5 och kontrollen hade tränats. Det gäller alla ladder-backbones, den
publicerade årskartan och det enhetliga schemat (v6). TESSERA är redan
omtränad som f5. Vad goda resultat betyder bestäms här, innan Prithvi har
tränats.

Läsningen görs på den frysta NFI-holdouten i ett eget tillägg, med samma
protokoll som läsning 3 i TESSERA-tillägget: parad blockbootstrap (50
km-rutor, 10 000 dragningar, seed 20260818), tvåsidigt 95 %-intervall och
ingen Holm-korrektion. Prithvi f5:s hårda huvud kallas e. Kontrollens hårda
huvud kallas b och andelsregeln på kontrollens fraktionshuvud c. Alla tre
villkoren ska gälla:

1. **Barrblandskog:** intervallet för ΔF1 = F1(e) − F1(c) ligger helt över
   0. Klass 28 är då signifikant bättre än att härleda blandningen ur
   kontrollens andelar.
2. **Rena klasser:** för ren tall och för ren gran ligger intervallet för
   ΔF1 = F1(e) − F1(b) inte helt under 0. Populationen är densamma som i
   villkor 2 i steg 3: v1:s tall och gran utan de härledda
   barrblandskogsytorna. En signifikant minskning räknas som en kostnad.
3. **Helheten:** i frysningens parade rapport, med 28 ihopslagen efter
   fraktionshuvudet, är Prithvi f5 inte signifikant sämre än kontrollen
   enligt rapportens eget test.

Valideringsmåtten från träningen ingår inte, eftersom de mäts mot varje
körnings egna etiketter. Inga villkor ändras efter att resultat har setts.
Omträningen startar på Tobias klartecken efter läsningen.

## LUCAS på tiles utanför träningen, förregistrerat

Godkänt av Tobias 2026-12-07, innan någon modell har körts på de hållna
punkterna.

**Varför.** Tillägg 2:s LUCAS-körning (moment 4) poängsatte 10 108 punkter,
men 10 037 av dem ligger på tiles som modellerna tränades på. Bara 71 ligger
på distill-splittens 53 hållna tiles. LUCAS-planen
(`lucas_validation_plan.md`, RL3) kräver hållna tiles för huvudresultatet.
Därför ger den körningen inget att fatta beslut på. Den här läsningen
poängsätter samma sex celler på LUCAS-punkter som ingen modell har sett
under träningen. Den ger inget automatiskt
utslag; besluten som följer är Tobias.

**Det som redan är sett.** Tillägg 2:s resultat: NFI-poängsättningen på
samma utvärderingsrötter som används här, och LUCAS på tränings-tiles. Ett
antal punkter per klass på hållna tiles, räknat 2026-12-07 utan någon modell
(privat evidens, `lucas-heldout-count-20261207.json`). Inget LUCAS-resultat
finns för punkterna på hållna tiles.

**Population.**
- Sanning: den svenska LUCAS-mängden (`lucas_truth_sweden.parquet`, sha256
  `eac52622…`; 2018 Copernicus och 2022 EU), utan klass −1 (LC1-koder
  som inte kan mappas eller observeras).
- Tiles, här kallade hållna tiles: frysningens (2026-10-27)
  utvärderingsrötter, 1 946 tiles: `holdout_eval_512`,
  `unified_v2_512_nfi2024_staging` och top-up-rötterna 2018, 2019, 2021 och
  2022.
- En punkt räknas bara om den ligger utanför varje tränings-tile, oavsett
  år (7 882 tiles, `tile_bbox_manifest.parquet`, sha256 `d5b5031b…`).
- Grödor (klass 11–21) räknas bara när punktens inventeringsår är tilens år.
  Övriga klasser poängsätts en gång, på den hållna tile vars år ligger
  närmast inventeringsåret; vid lika avstånd väljs det tidigare året, och
  bland tiles med samma år den vars centrum ligger närmast punkten.
- Räkningen 2026-12-07 gav 2 465 poängsättbara punkter: tallskog 295,
  granskog 263, lövskog 120, blandskog 367, vatten 653, våtmark 188,
  buskdominerad mark 255, öppen mark 112, öppen mark utan vegetation 91,
  bebyggelse 57, och grödor bara ett sextiotal. Indexet som byggs ska ge
  samma antal per klass före validatorns 504 px-beskärning; avviker det
  stoppas körningen. Antalet poängsatta punkter efter beskärningen redovisas
  separat.
- Känslighet: samma läsning på enbart årsmatchade punkter (1 215).

**Celler.** Tillägg 2:s sex, med samma checkpoints (sha256 pinnade av
tillägg 2:s manifest `c8d15427…`) och samma modell- och inferenskod.
Indexkoden är ny, så imagen byggs om och pinnas i ett eget steg. Cellerna:
`im023_f5`, `im023_main`, `im023_control`, `r4`, `im023_prithvi_f5`,
`im023_prithvi_control`.

**Mått,** som i tillägg 2:s moment 4:
- Hårda huvudet med 28 ihopslagen efter fraktionshuvudet: total
  överensstämmelse, κ och F1 per klass med minst 20 punkter. Klass 28 före
  sammanslagningen redovisas som en kolumn utan poäng.
- Fraktionshuvudet: argmax av tall/gran/löv mot LUCAS dominerande trädslag,
  och mixedness-AUC.

**Jämförelser.** Parade skillnader med blockbootstrap (50 km-rutor i
EPSG:3006, tilldelade efter punktens koordinat, 10 000 dragningar, seed
20260818), tvåsidigt 95 %-intervall, ingen Holm-korrektion:
1. TESSERA f5 − main,
2. TESSERA f5 − R4 (den serverade modellen),
3. Prithvi f5 − Prithvi-kontrollen,
4. Prithvi f5 − TESSERA f5.

Var och en på total överensstämmelse, F1 för tallskog, granskog, lövskog
och blandskog, och fraktionshuvudets argmax-överensstämmelse. En skillnad
räknas som visad om hela intervallet ligger på ena sidan om 0. Ett
intervall som omfattar 0 visar att ingen skillnad påvisats, inte att den
saknas. Odefinierade dragningar: intervallet saknas och ingen slutsats dras.

**Ordning,** varje steg på Tobias klartecken: den här texten, kod och tester
i en PR (index över utvärderingsrötterna, validatorn läser tiles från flera
rötter), indexbygget med kontroll mot räkningen, inferens och poängsättning
på `ice` (2080 Ti), sist den privata posten. Resultaten hålls privata till
publiceringen. Inga villkor ändras efter att resultat har setts.
