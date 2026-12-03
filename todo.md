**Ja, i huvudsak.** Jag körde alla 16 kodceller i `main1.ipynb` från en tom Python-session och jämförde beräkningarna med labb-PDF:en, boken och föreläsningarna. Uppgift **2, 4 och 5** ger de efterfrågade numeriska resultaten. I **3b och 3c** räknar du rätt men har kommenterat bort utskriften av svaret. I **uppgift 1** finns två modellval som påverkar hur figurerna ska tolkas.

## 1. Poisson och Gamma i figurerna

**1a – De observerade staplarna är rätt.** För varje åldersklass räknar du hur många försäkringar som har precis 0, 1 respektive 2 skador. Sedan tar du logaritmen av de tre antalen, precis som uppgiften ber om.

Frågan gäller **Poissonstaplarna**. I `predict_poisson` använder du `claims_in_class.mean()`. Då får varje försäkring i åldersklassen samma förväntade skadeantal. Det är en rimlig läsning av labbens formulering *“a Poisson distribution fitted to the data”*. Föreläsning 5, s. 7, använder däremot försäkringstiden \(w_i\). En försäkring som löpt i två år får då dubbelt så många förväntade skador som en som löpt i ett år. Med en gemensam årsfrekvens för åldersklassen blir beräkningen

\[
\hat\mu=\frac{\sum_i N_i}{\sum_i w_i},
\qquad
\widehat{\text{antal försäkringar med }k\text{ skador}}
=\sum_i e^{-w_i\hat\mu}\frac{(w_i\hat\mu)^k}{k!}.
\]

Det gör skillnad i **dina data**. För fordon som är 2–4 år observeras **9 försäkringar med två skador**. Din funktion förutsäger **1,15**. Med försäkringstiden blir det **3,04**, före logaritmering. Min tidigare förklaring av `predict_poisson` borde ha gjort det antagandet tydligt. Om du vill följa föreläsningens modell är det här den viktigaste metodändringen. Det finns också fyra försäkringar med registrerad skada trots `DURATION == 0`, vilket behöver hanteras uttryckligen om du använder exponering på försäkringsnivå.

**1b – Histogrammen och medelvärdeslinjerna är rätt för de observationer du visar.** Du väljer positiv `SKADKOST / ANTSKAD`, delar upp per fordonsålder och använder `density=True`, så kurvan och histogrammet har samma skala.

Detaljen gäller den orange kurvan. Föreläsning 6, s. 1, visar att genomsnittskostnaden för en försäkring med \(w\) skador följer \(\mathrm{Gamma}(w\alpha,w\beta)\). Din `fit_gamma` följer den formeln och väger sedan ihop kurvorna för försäkringar med en respektive två skador. Det passar histogrammet, som innehåller båda grupperna. **Kurvan är alltså en blandning av gammatätheter**, medan uppgiften ordagrant ber om *“a Gamma pdf”*. Om du behåller modellen skulle jag beskriva den med en mening och kalla kurvan `Fitted gamma mixture`. Om du följer ordalydelsen strikt ska du i stället anpassa en enda gammafördelning per åldersklass.

## 2–5. Tariff, osäkerhet och ML-ekvationer

| Uppgift | Vad jag verifierade |
|---|---|
| **2 – Aggregering och nyckeltal** | **Rätt.** Alla 64 548 försäkringar kommer med i grupperingen. Du räknar frekvens per tusen försäkringsår enligt tabellen på s. 5, skadekostnad per skada och riskpremie per försäkringsår. Cellen med högst duration är zon 4, MC-klass 5, åldersklass 3, bonusklass 3, med **3 742,19 försäkringsår**. |
| **3 – Relativiteter** | **Modellerna är rätt.** Dina referensnivåer `(4, 3, 3, 3)` stämmer med tabell 2.8 på s. 36. Frekvensmodellen använder skadeantal och `log(DURATION)` som offset. Severity-modellen använder genomsnittlig skadekostnad och antal skador som vikt. Produkten `frequency_rel * severity_rel` följer bokens avsnitt 2.3.4. **Visa även β-tabellerna och intercepten i 3b och 3c.** Båda utskrifterna är bortkommenterade. Intercepten ska bli **−6,06** respektive **9,28**. |
| **4 – Dispersion, standardfel och intervall** | **Rätt när notebooken körs uppifrån.** Du skattar dispersionen från **670 enskilda försäkringar** med **17 skattade parametrar**. Det ger \(\hat\phi=1,33272\). Standardfelen bygger på informationsmatrisen. För 95-procentsintervallen använder du \(\hat\beta\pm1,96\,SE\) och exponentierar båda gränserna för relativiteterna. Det stämmer med metoden i föreläsningarna 7–8. |
| **5 – Fisher scoring och Newton–Raphson** | **Rätt för både frekvens och severity.** Jag jämförde alla skattade relativiteter med uppgift 3. Största avvikelsen var mindre än \(5\cdot10^{-9}\). För Poisson får metoderna samma uppdatering. För Gamma använder din Fisher-funktion vikten \(w_i\) och din Newton-funktion \(w_i y_i/\mu_i\), vilket är den relevanta skillnaden mellan förväntad och observerad information här. |

## Två saker att fixa i själva notebooken

1. **I 3a skriver du över rådata** med `data = pd.concat([cells, dummy], axis=1)`. Om du sedan kör om uppgift 2 har `data` inte längre kolumnerna `FORDALD` och `BONUSKL`. Ge den sammanslagna tabellen ett eget namn, exempelvis `cells_with_dummies`.
2. **I 4a hämtar du parametrarna från den modell som kördes senast.** `fitted_mdl` och `beta` används för både frekvens och severity. Om du kör om 3b och sedan 4a kan du därför få en felaktig dispersion utan ett felmeddelande. Du har redan sparat `beta_sev` i 3c. Använd den för interceptet, koefficienterna och antalet parametrar i 4a.
