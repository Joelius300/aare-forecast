- [x] schauen ob es spannende unterschiede gibt bei finding tt change mit dem alten modell & MEAN features, nicht wie beim
  lr-dev wo es mit FIRST features war
    - [x] joa, siehe notebook 24
- [x] nowcasting_temp 1.1 trainieren mit FIRST features und höherem diff_threshold.
- [x] nowcasting_temp 1.1 deployen
- [x] target in db für accuracy berechnung updaten bzw. löschen und mit neuer Version von influx2db ersetzen.
- [x] nowcasting_temp 1.0 forecasts als parquet runterschreiben (/data/2026-05_bug-fixing/live_nowcasting_temp-1.0.parquet)
- [x] alle nowcasting_temp 1.0 timestamps simulieren mit dem damaligen modell und MEAN features. das ablegen als gut
  benanntes dataset (auch in dvc aber naja ist ja eh nicht gepusht). Name: sim_nowcasting_temp-1.0.parquet
- [ ] dieselben timestamps einmal mit nowcasting_temp 1.0-diffpatch simulieren zum schauen wie viel besser das performt ohne
  diesen blöden bug bzw. 1:1 Vergleich machen (oder ist das nicht mehr nötig?)
- [x] alle nowcasting_temp 1.0 timestamps mit nowcasting_temp 1.1 und FIRST features simulieren. ablegen als
  sim_nowcasting_temp-1.1.parquet
- [x] measurement data von influx holen mit bester (langsamer) Methode also interpolate + time.minute == 0. Als parquet
  abspeichern "actual_target_same_period.parquet"
- [x] notebook das 1. Metriken für diese drei Modellvarianten sowie live db forecasts berechnet und 2. alle interaktiv
  plottet zum Vergleich.
    - [x] wir erwarten, dass nowcasting_temp 1.1 deutlich besser ist als nowcasting_temp 1.0 auf das präziseste target. joa plusminus.
    - [x] wir hoffen, dass nowcasting_temp 1.1 so gut ist, dass auch die ersten Stunden an Tagen mit hohen Fluktuationen
      plausibel aussehen. jää scho nid gad.
    - [ ] wir hoffen, dass die simulierten forecasts mit dem prod model nicht substanziell besser sind (nur den ersten pro
      Stunde anschauen). Wenn schon, dann müssen wir das run schedule überdenken, da die tt Messungen etwas langsam
      aktualisiert werden. <-- das muesch vilech nomau aluege
- [x] evaluieren, wie gross der Unterschied ist gerade bei den kritischen Tagen, also dort wo die Temperatur schnell
  anstieg (und das bisherige richtig schlecht failte). > mit beiden fixes zusammen gemacht, aber nicht verglichen mit diffpatch. so oder so, es ist sicher besser aber weit weg von perfekt.
- [x] nachschauen, ob tt von meteotest eher MEAN oder FIRST feature gleicht. Könnte auch dort definitiv drift auslösen.
- [x] vergleich 00, 10 und 15 forecasts. kann auch simuliert werden. ist aber eigentlich klar, dass 15 am besten wird.
      das einzig spannende da wäre Vergleich zwischen 01:00 horizon 1 (02:00) und 00:15 horizon 2 (02:00) aka ist es wirklich
      besser die letzte Vorhersage zu nutzen, wenns fast 1h her ist.
- [x] preliminary analyse zu Vorhersagen mit Messwerten vs Vorhersagen, kann simulation als mit Vorhersagen nutzen.
- [ ] continuous aggregates für accuracy dashboard und grafana updaten
- [ ] accuracy monitoring für die ersten lags bei allen schedules also avg lag 1 error bei 01, 09, 16 und 46! könnte wichtig sein.
- [ ] je nach Zeit überlegen, ob die bias correction noch Sinn macht umzusetzen
- [x] baseline test eval nochmal machen
- [ ] docs anpassen, v.a. landing page, report und models.md. dann architecture und readme.
  - [x] report und models.md
  - [x] landing page
  - [x] readme
  - [ ] architecture
- [ ] rename nowcasting_temp to shortcast_temp or something like that. nowcasting would be 10min values for the next 3-6 hours.
  longcasting would be the next 5-10 days.
- [x] try training the model with only 48h horizon, is it better for short horizons?
- [x] modell mit lag 2 auch noch, hat ja aktuell nur 1, 6, etc.
