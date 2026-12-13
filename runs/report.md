# ConceptEyeTaxonomy2: report

## Stage 1: the residue, no model

### A. How much is one shared 'known phrase' direction?

Matched pairs (a WordNet compound and its control with the same last word). *Residue win*: the real compound has more of its length outside its words' span. *Specific win*: the same after removing the chunk direction (estimated on the other half of the compounds). *Chunk win*: the chunk direction alone tells which is real.

|Words|WordNet says|n|Residue win|Residue gap|Specific win|Specific gap|Chunk win|
|---|---|---|---|---|---|---|---|
|2|compositional|8994|0.8062|0.1508|0.7124|0.0876|0.9345|
|2|not compositional|4464|0.8412|0.1861|0.7834|0.1307|0.9214|
|3|compositional|260|0.8538|0.1729|0.7269|0.0841|0.9846|
|3|not compositional|140|0.8929|0.2009|0.7143|0.1133|0.9929|

The chunk direction as a phrase detector (WordNet compounds against random combos, AUC):

|Words|Chunk direction|Residue size|
|---|---|---|
|2|0.9237|0.8166|
|3|0.9763|0.8387|

Words the chunk direction points at: nightlife, imperialism, synagogue, nationalism, jihad, locksmith, leukemia, fascism, firearm, sitcom, foreclosure, adultery, anesthesia, acupuncture, manslaughter.
Away from it: biz, march, prat, dak, mater, kin, sect, gad, ade, arb.

### B. Does the residue point at WordNet's category?

cos(state, nearest category word), real compound minus its control, against the real compound's categories (words 1-3 hypernym steps above any of its first 3 WordNet senses).

|State|Words|WordNet says|n|Mean|95% CI|Share > 0|
|---|---|---|---|---|---|---|
|full state|2|compositional|8994|-0.0072|[-0.0092, -0.0054]|0.4424|
|full state|2|not compositional|4464|0.0223|[0.0197, 0.0253]|0.5822|
|full state|3|compositional|260|-0.0127|[-0.0237, -0.0012]|0.3885|
|full state|3|not compositional|140|0.0304|[0.0142, 0.047]|0.6|
|residue|2|compositional|8994|0.0226|[0.0208, 0.0244]|0.5728|
|residue|2|not compositional|4464|0.0422|[0.0397, 0.0449]|0.6747|
|residue|3|compositional|260|0.0205|[0.0101, 0.0315]|0.5538|
|residue|3|not compositional|140|0.0544|[0.0399, 0.0707]|0.75|
|specific residue|2|compositional|8994|0.0302|[0.0285, 0.0319]|0.6298|
|specific residue|2|not compositional|4464|0.0482|[0.0458, 0.0507]|0.7182|
|specific residue|3|compositional|260|0.0251|[0.0152, 0.0357]|0.6077|
|specific residue|3|not compositional|140|0.0583|[0.0453, 0.0729]|0.7786|

Rank of the best category word among all 8,000 words by closeness to the specific residue:

|Who|WordNet says|n|Median rank|In top 20|
|---|---|---|---|---|
|control|not compositional|4604|2993.0|0.0265|
|control|compositional|9254|2775.5|0.0421|
|real|not compositional|4604|1006.0|0.1423|
|real|compositional|9254|1361.0|0.1094|

### C. Words nearest the residue

|Phrase|WordNet compositional|WordNet categories|Whole state near|Specific residue near|
|---|---|---|---|---|
|lip service|no|deceit|homage, hypocrisy, mockery, disdain, ridicule, scorn|homage, mockery, hypocrisy, disdain, scorn, ridicule|
|straw man|no|image, argument, cheat|misinformation, hoax, stereotype, analogy, parody, defamation|misinformation, hoax, parody, stereotype, analogy, bluff|
|free will|no|power|democracy, conscience, faith, humility, autonomy, morality|faith, autonomy, morality, karma, humility, conscience|
|jet lag|no|fatigue|insomnia, malaria, migraine, nightlife, nostalgia, extradition|insomnia, exhaustion, nostalgia, migraine, extradition, malaria|
|day care|no|childcare|daycare, kindergarten, childcare, preschool, schooling, nursery|daycare, kindergarten, preschool, childcare, nursery, schooling|
|dark horse|no|candidate|cavalry, phantom, hero, powerhouse, pony, warrior|insider, contender, savvy, blockbuster, powerhouse, jackpot|
|fair use|yes|enjoyment|defamation, plagiarism, copyright, slander, piracy, censorship|defamation, plagiarism, copyright, infringement, slander, piracy|
|credit crunch|no|condition|recession, austerity, bankruptcy, foreclosure, globalization, inflation|recession, austerity, crisis, bankruptcy, inflation, shortage|
|motor home|no||camper, caravan, camping, tent, hostel, yacht|camper, caravan, camping, tent, yacht, trailer|
|power point|yes|outlet|projector, keynote, presentation, presenter, poster, highlight|keynote, projector, presentation, presenter, video, poster|
|least common multiple|yes|product|lcm, multiplication, factorial, quotient, divisor, wavelength|lcm, multiplication, divisor, quotient, factorial, permutation|
|goal line|yes|mark|referee, goalie, touchdown, goalkeeper, halftime, inning|referee, kickoff, touchdown, halftime, goalie, outfield|
|fire truck|yes||ambulance, firefighter, helicopter, tram, submarine, courthouse|firefighter, ambulance, dispatcher, police, policeman, hospital|
|white lie|yes|falsehood|placebo, lying, joke, falsehood, mischief, hoax|placebo, prank, joke, mischief, hoax, falsehood|
|cold war|no|hostility|communist, apartheid, communism, imperialism, socialist, fascism|communist, apartheid, socialist, communism, imperialism, neoliberal|
|black market|yes|class, marketplace|counterfeit, marketplace, merchant, blacklist, underworld, prostitute|counterfeit, underworld, covert, mafia, piracy, blacklist|
|small talk|no|chat|flirting, slang, talking, nightlife, flirt, speaking|flirting, slang, flirt, etiquette, nightlife, incest|
|dead end|no|situation, passage|deadlock, alley, boring, sideline, inevitable, barren|alley, niche, boring, deadlock, sideline, loophole|
|blind spot|no|point, topic|spotting, blindness, loophole, slit, spoiler, flaw|loophole, weakness, limitation, downtime, inability, flaw|
|glass ceiling|yes|roof|loophole, centerpiece, bottleneck, censorship, cupboard, lockdown|loophole, lockdown, empowerment, privilege, battleground, confinement|
|brain drain|yes|depletion|manpower, immigrant, genocide, migration, immigration, racism|manpower, migration, immigrant, recruitment, immigration, genocide|
|elbow grease|no|labor|goggles, wrench, forearm, vinegar, shovel, lipstick|geek, gee, nerd, grunt, earnest, brute|
|salad days|no|period|day, colors, payday, years, colours, weekday|majors, agora, youngster, payday, battleground, beau|
|sweet tooth|no|appetite|craving, thirst, appetite, snack, candy, dessert|craving, appetite, penchant, thirst, greed, munch|
|flea market|yes|marketplace|marketplace, festival, concert, boutique, supermarket, nightlife|festival, concert, boutique, auction, nightlife, exhibition|
|iron curtain|no|barrier|fence, veil, twilight, apartheid, blackout, hysteria|berlin, brink, apartheid, twilight, intrigue, enlightenment|
|community chest|no|charity|monopoly, jeopardy, checker, roulette, gum, allowance|monopoly, jeopardy, contestant, allowance, roulette, gum|
|drug bust|no|seizure|arrest, crackdown, forfeiture, indictment, customs, prosecutor|arrest, crackdown, forfeiture, indictment, enforcement, authorities|
|high horse|no|attitude|arrogance, boast, loser, asshole, coward, brag|boast, arrogance, brag, asshole, standpoint, loser|
|square one|no|situation|homer, jeopardy, chooser, nova, infinity, halo|homer, jeopardy, halo, genesis, chooser, nova|
|shoe string|no|measure, lace|rope, cords, thread, strap, chain, wire|rope, cords, thread, strand, chain, cord|
|close call|no|accomplishment|brink, coincidence, dilemma, debacle, thriller, standoff|brink, debacle, dilemma, coincidence, showdown, thriller|
|daylight saving|no|time|overtime, vending, recycling, savings, prohibition, segregation|vending, overtime, prohibition, jerk, amnesty, diesel|
|elder hand|no|player|hands, homer, granny, putt, smith, links|homer, putt, bye, links, buzz, granny|
|quarter tone|no|interval|forte, octave, teaspoon, tuner, notation, tempo|forte, indie, octave, notation, funk, chooser|
|window dresser|no|artisan|cleaners, logger, dressing, eater, builder, stripper|logger, responder, eater, decorator, cleaners, builder|
|whip hand|no|superiority|hands, handler, haste, handicap, standpoint, turnaround|standpoint, consideration, turnaround, meantime, then, behalf|
|sky wave|no|radiation|satellite, radar, wavelength, antenna, haze, transmitter|transmitter, radar, satellite, tuner, antenna, thrust|
|daylight savings|no|time|vending, recycling, overtime, seasonal, amnesty, clocks|vending, overtime, amnesty, clocks, curry, seasonal|
|slip ring|no|connection|coupling, indexer, hinge, joystick, gearbox, rotary|coupling, rotary, indexer, spline, pivot, crank|
|type family|no|character|trait, interface, allocator, class, delegate, mutation|trait, allocator, mutation, lambda, delegate, interface|
|head restraint|no|cushion|upholstery, headset, buckle, bedding, cushion, windshield|upholstery, buckle, cushion, bedding, tuner, douche|
|board foot|no|unit|ounce, inch, pound, acre, tablespoon, gallon|fray, logger, ounce, pound, fuss, figuring|
|upper hand|no|superiority|disadvantage, advantage, downside, drawback, standpoint, forefront|disadvantage, advantage, downside, drawback, standpoint, superiority|
|battle royal|no|disturbance|wrestling, wrestler, rally, rematch, duel, brawl|wrestling, rematch, wrestler, rally, matchmaking, contender|
|coffee ring|no|cake|burner, rings, grill, sieve, rim, grille|burner, squirt, frying, smear, streak, spraying|
|brittle star|no|animal|squid, crab, lobster, clam, shrimp, insect|squid, lobster, crab, clam, shrimp, insect|
|jail bird|no|criminal|bastard, bitch, killer, jerk, asshole, loser|loser, killer, bastard, asshole, jerk, outlaw|
|car pool|no|set|taxi, taxis, haul, commute, park, allowance|haul, browse, commute, taxi, allowance, taxis|
|carriage return|no|operation|hyperlink, reset, bold, punctuation, null, serif|bold, reset, punctuation, comma, hyperlink, formatting|

### D. Kinship: do WordNet-close compounds (no shared word) have close residues?

Spearman between cosine and WordNet similarity (best Wu-Palmer over the compounds' first 3 senses).

|State|Pairs|rho|
|---|---|---|
|full state|30000|0.2244|
|residue|30000|0.0971|
|specific residue|30000|0.1285|
|specific residue (same pairs)|24449|0.1113|
|controls' specific residue (same pairs)|24449|0.0727|

Nearest other compound with no shared word: its mean WordNet similarity.

|By|n|Mean WordNet similarity|
|---|---|---|
|full state|2929|0.5428|
|specific residue|2981|0.4966|
|random partner|30000|0.2515|

## Stage 2: Qwen

### The word tree renamed

Share of branches whose top name is a WordNet ancestor of every member, three readings of the same answers; chance = names shuffled among branches of the same size. *Distinct*: different top names / branches.

|Reading|On ancestry|Shuffled|Distinct|Most common names|
|---|---|---|---|---|
|raw|0.1768|0.0587|0.048|noun, concept, object, substance, person, entity, material, animal, event, tool, plant, container|
|cal|0.1479|0.0136|0.1151|concept, noun, person, tool, object, measure, quality, feeling, material, process, animal, substance|
|con|0.1465|0.0559|0.1275|concept, noun, object, entity, substance, material, person, tool, event, animal, container, phenomenon|

By branch size (on ancestry):

|Reading|2-2|3-5|6-20|21-100|101+|
|---|---:|---:|---:|---:|---:|
|raw|0.2448|0.1832|0.0867|0.0125|0.0|
|cal|0.2273|0.1386|0.0486|0.0063|0.0|
|con|0.2074|0.1436|0.0686|0.0271|0.0164|

### Six readouts of the same phrase

Lift of WordNet's category words (log-probability over the untouched slot), real compound minus its control, per readout and question.

|Readout|WordNet says|n|Mean|95% CI|Share > 0|
|---|---|---|---|---|---|
|band:kind|compositional|1500|0.8062|[0.5056, 1.0883]|0.5273|
|band:kind|not compositional|1500|2.7528|[2.4678, 3.0443]|0.6713|
|band:mean|compositional|1500|2.5477|[2.2417, 2.851]|0.636|
|band:mean|not compositional|1500|5.3473|[4.9999, 5.7056]|0.7807|
|band:name|compositional|1500|1.9408|[1.6208, 2.2668]|0.596|
|band:name|not compositional|1500|5.047|[4.6975, 5.4038]|0.7727|
|random:kind|compositional|1500|-0.405|[-0.5731, -0.2422]|0.4487|
|random:kind|not compositional|1500|-0.3744|[-0.5429, -0.1968]|0.4567|
|random:mean|compositional|1500|-0.5721|[-0.8188, -0.3241]|0.448|
|random:mean|not compositional|1500|-0.6714|[-0.9182, -0.4168]|0.45|
|random:name|compositional|1500|-0.4177|[-0.6779, -0.1802]|0.4773|
|random:name|not compositional|1500|-0.3636|[-0.619, -0.1181]|0.4787|
|residue:kind|compositional|1500|1.8131|[1.4688, 2.1564]|0.592|
|residue:kind|not compositional|1500|3.7042|[3.3751, 4.0224]|0.71|
|residue:mean|compositional|1500|2.6583|[2.2928, 3.0366]|0.644|
|residue:mean|not compositional|1500|4.6537|[4.2786, 5.0097]|0.7293|
|residue:name|compositional|1500|2.5862|[2.2472, 2.9437]|0.6367|
|residue:name|not compositional|1500|4.8247|[4.4567, 5.1872]|0.752|
|specific:kind|compositional|1500|1.8922|[1.5914, 2.2097]|0.5993|
|specific:kind|not compositional|1500|3.631|[3.3175, 3.9438]|0.706|
|specific:mean|compositional|1500|2.6438|[2.2865, 3.0013]|0.632|
|specific:mean|not compositional|1500|4.643|[4.2862, 5.0205]|0.7367|
|specific:name|compositional|1500|2.34|[1.9965, 2.6719]|0.6207|
|specific:name|not compositional|1500|4.5936|[4.2321, 4.9319]|0.734|
|state:kind|compositional|1500|1.3158|[1.0746, 1.5637]|0.578|
|state:kind|not compositional|1500|3.3548|[3.098, 3.6288]|0.7407|
|state:mean|compositional|1500|2.7859|[2.4873, 3.0972]|0.6633|
|state:mean|not compositional|1500|5.6119|[5.2646, 5.9553]|0.8047|
|state:name|compositional|1500|2.8879|[2.5992, 3.1759]|0.6673|
|state:name|not compositional|1500|5.8587|[5.5095, 6.223]|0.81|
|text:kind|compositional|1500|2.4779|[2.1261, 2.8151]|0.6313|
|text:kind|not compositional|1500|4.3334|[3.9867, 4.6796]|0.736|
|text:mean|compositional|1500|5.0595|[4.7096, 5.4659]|0.7407|
|text:mean|not compositional|1500|8.1077|[7.6885, 8.5155]|0.842|
|text:name|compositional|1500|3.7426|[3.355, 4.1402]|0.6867|
|text:name|not compositional|1500|7.0057|[6.5848, 7.4052]|0.8033|

What the real compound's top answer is (raw = Qwen's top word, cal = calibrated):

|Readout|Read|WordNet says|n|Last word|Modifier|WordNet ancestor|Same as with the text|Other|
|---|---|---|---|---|---|---|---|---|
|band:kind|raw|compositional|1500|0.1247|0.002|0.3427|0.3407|0.19|
|band:kind|raw|not compositional|1500|0.0613|0.0067|0.3727|0.3633|0.196|
|band:kind|cal|compositional|1494|0.2229|0.0007|0.2758|0.2724|0.2282|
|band:kind|cal|not compositional|1491|0.1482|0.0127|0.2636|0.3011|0.2743|
|band:mean|raw|compositional|1500|0.588|0.0133|0.1073|0.1327|0.1587|
|band:mean|raw|not compositional|1500|0.5007|0.0367|0.12|0.1707|0.172|
|band:mean|cal|compositional|1488|0.5974|0.0195|0.0867|0.1196|0.1767|
|band:mean|cal|not compositional|1486|0.5296|0.031|0.0875|0.148|0.2039|
|band:name|raw|compositional|1500|0.7333|0.0147|0.06|0.0727|0.1193|
|band:name|raw|not compositional|1500|0.6367|0.0333|0.0753|0.1027|0.152|
|band:name|cal|compositional|1500|0.7167|0.0213|0.0447|0.0793|0.138|
|band:name|cal|not compositional|1499|0.5977|0.042|0.0487|0.1254|0.1861|
|random:kind|raw|compositional|1500|0.0|0.0007|0.1287|0.114|0.7567|
|random:kind|raw|not compositional|1500|0.0|0.0|0.0973|0.1113|0.7913|
|random:kind|cal|compositional|1499|0.0007|0.0007|0.0327|0.01|0.956|
|random:kind|cal|not compositional|1496|0.0007|0.0|0.0348|0.0134|0.9512|
|random:mean|raw|compositional|1500|0.0|0.0013|0.012|0.0013|0.9853|
|random:mean|raw|not compositional|1500|0.0007|0.0|0.01|0.002|0.9873|
|random:mean|cal|compositional|1430|0.0007|0.0007|0.0049|0.0|0.9937|
|random:mean|cal|not compositional|1422|0.0007|0.0|0.0014|0.0014|0.9965|
|random:name|raw|compositional|1500|0.0007|0.0|0.0047|0.0033|0.9913|
|random:name|raw|not compositional|1500|0.0|0.0|0.0053|0.002|0.9927|
|random:name|cal|compositional|1500|0.0|0.0|0.0007|0.0|0.9993|
|random:name|cal|not compositional|1500|0.0|0.0|0.0013|0.0|0.9987|
|residue:kind|raw|compositional|1500|0.0847|0.02|0.2527|0.1673|0.4753|
|residue:kind|raw|not compositional|1500|0.0407|0.0133|0.3187|0.1833|0.444|
|residue:kind|cal|compositional|1477|0.1266|0.0217|0.1875|0.1009|0.5633|
|residue:kind|cal|not compositional|1485|0.0936|0.0168|0.2061|0.1286|0.5549|
|residue:mean|raw|compositional|1500|0.2733|0.056|0.1127|0.0753|0.4827|
|residue:mean|raw|not compositional|1500|0.2113|0.0607|0.1353|0.1187|0.474|
|residue:mean|cal|compositional|1484|0.2143|0.0465|0.0842|0.0943|0.5606|
|residue:mean|cal|not compositional|1485|0.1717|0.0411|0.0956|0.1158|0.5758|
|residue:name|raw|compositional|1500|0.3333|0.048|0.0807|0.0347|0.5033|
|residue:name|raw|not compositional|1500|0.2707|0.072|0.09|0.06|0.5073|
|residue:name|cal|compositional|1498|0.2377|0.0421|0.0654|0.0621|0.5928|
|residue:name|cal|not compositional|1500|0.184|0.0447|0.0727|0.0887|0.61|
|specific:kind|raw|compositional|1500|0.0767|0.018|0.2447|0.1507|0.51|
|specific:kind|raw|not compositional|1500|0.026|0.012|0.2933|0.1747|0.494|
|specific:kind|cal|compositional|1483|0.118|0.0196|0.1612|0.0937|0.6076|
|specific:kind|cal|not compositional|1493|0.0831|0.0127|0.1875|0.1145|0.6021|
|specific:mean|raw|compositional|1500|0.2867|0.044|0.11|0.076|0.4833|
|specific:mean|raw|not compositional|1500|0.2107|0.0487|0.1307|0.1067|0.5033|
|specific:mean|cal|compositional|1480|0.2311|0.0358|0.0858|0.0865|0.5608|
|specific:mean|cal|not compositional|1482|0.1694|0.0324|0.0897|0.1134|0.5951|
|specific:name|raw|compositional|1500|0.3247|0.0413|0.0813|0.0373|0.5153|
|specific:name|raw|not compositional|1500|0.2627|0.0587|0.082|0.0573|0.5393|
|specific:name|cal|compositional|1500|0.2333|0.028|0.0647|0.0553|0.6187|
|specific:name|cal|not compositional|1499|0.1875|0.034|0.0747|0.0841|0.6197|
|state:kind|raw|compositional|1500|0.2173|0.014|0.292|0.164|0.3127|
|state:kind|raw|not compositional|1500|0.1273|0.0127|0.3227|0.202|0.3353|
|state:kind|cal|compositional|1476|0.3882|0.021|0.1714|0.1186|0.3008|
|state:kind|cal|not compositional|1492|0.2916|0.0188|0.1944|0.1528|0.3425|
|state:mean|raw|compositional|1500|0.5567|0.0353|0.1127|0.13|0.1653|
|state:mean|raw|not compositional|1500|0.4807|0.0527|0.122|0.1573|0.1873|
|state:mean|cal|compositional|1499|0.5364|0.04|0.0974|0.1374|0.1888|
|state:mean|cal|not compositional|1497|0.4529|0.0468|0.0848|0.1563|0.2592|
|state:name|raw|compositional|1500|0.722|0.0433|0.0533|0.0373|0.144|
|state:name|raw|not compositional|1500|0.6347|0.0673|0.0567|0.068|0.1733|
|state:name|cal|compositional|1500|0.662|0.0553|0.0527|0.0567|0.1733|
|state:name|cal|not compositional|1500|0.5607|0.064|0.0527|0.0973|0.2253|
|text:kind|raw|compositional|1500|0.1093|0.0127|0.3627|0.0|0.5153|
|text:kind|raw|not compositional|1500|0.0513|0.024|0.3667|0.0|0.558|
|text:kind|cal|compositional|1493|0.1708|0.0355|0.2699|0.0|0.5238|
|text:kind|cal|not compositional|1495|0.1124|0.0488|0.2595|0.0|0.5793|
|text:mean|raw|compositional|1500|0.3967|0.202|0.114|0.0|0.2873|
|text:mean|raw|not compositional|1500|0.2633|0.28|0.112|0.0|0.3447|
|text:mean|cal|compositional|1491|0.3736|0.2401|0.0838|0.0|0.3025|
|text:mean|cal|not compositional|1487|0.2347|0.2892|0.0935|0.0|0.3826|
|text:name|raw|compositional|1500|0.3853|0.3353|0.0793|0.0|0.2|
|text:name|raw|not compositional|1500|0.2793|0.3647|0.1007|0.0|0.2553|
|text:name|cal|compositional|1500|0.322|0.372|0.056|0.0|0.25|
|text:name|cal|not compositional|1499|0.1935|0.3943|0.064|0.0|0.3482|

Lift of the last word itself:

|Readout|Who|Head lift|
|---|---|---|
|band:kind|real|13.4434|
|band:kind|control|17.0|
|band:mean|real|23.9315|
|band:mean|control|25.5356|
|band:name|real|25.9312|
|band:name|control|26.9621|
|random:kind|real|2.2605|
|random:kind|control|2.5531|
|random:mean|real|7.9413|
|random:mean|control|8.4577|
|random:name|real|10.6749|
|random:name|control|10.9217|
|residue:kind|real|11.5601|
|residue:kind|control|13.0117|
|residue:mean|real|19.6313|
|residue:mean|control|21.8111|
|residue:name|real|22.2354|
|residue:name|control|23.7681|
|specific:kind|real|11.4583|
|specific:kind|control|12.8422|
|specific:mean|real|19.7427|
|specific:mean|control|21.6093|
|specific:name|real|22.1756|
|specific:name|control|23.6338|
|state:kind|real|17.027|
|state:kind|control|19.0649|
|state:mean|real|24.1719|
|state:mean|control|25.821|
|state:name|real|26.1356|
|state:name|control|27.0844|
|text:kind|real|12.4085|
|text:kind|control|13.7184|
|text:mean|real|22.5496|
|text:mean|control|21.0851|
|text:name|real|23.1653|
|text:name|control|22.4683|

Non-compositional compounds, asked *What does the item above mean?* (sorted by the specific residue's category lift):

|Phrase|WordNet|Text|Band|Block 8 state|Specific residue|Control|Control's residue|
|---|---|---|---|---|---|---|---|
|hit man|murderer|criminal|criminal|assassin|assassin|millennium man|hero|
|neutral spirits|alcohol|spirit|spirit|alcohol|alcohol|cast spirits|mourn|
|brush cut|haircut|cut|cut|cut|haircut|daylight cut|ref|
|safety hat|helmet|protection|protective|protective|helmet|governed hat|protective|
|eye socket|cavity|socket|bone|cavity|cavity|prophet socket|pcie|
|home invasion|burglary|invasion|invasion|invasion|invasion|pan invasion|invasion|
|public relations|promotion|public|communication|publicity|publicity|die relations|relationship|
|tape machine|recorder|device|device|recorder|recorder|club machine|machine|
|unemployment rate|percentage|measure|measure|rate|percentage|anxiety rate|rate|
|triple jump|athletics|jump|jump|jump|sprint|sentence jump|jump|
|police state|dictatorship|totalitarian|state|totalitarian|totalitarian|expansion state|state|
|grade separation|crossing|separ|separ|separation|crossing|list separation|separation|
|belly flop|dive|fall|flop|plunge|plunge|readiness flop|failure|
|air cover|protection|protection|protection|cover|protection|infection cover|cover|
|field trip|excursion|experience|trip|excursion|excursion|detail trip|trail|
|house arrest|confinement|restr|constraint|detention|supervision|waste arrest|arrest|
|low spirits|depression|des|low|depression|depressed|mean spirits|ghost|
|child support|payment|legal|legal|financial|financial|column support|support|
|cottage pie|dish|pie|pie|pie|dish|concern pie|pie|
|executive director|administrator|leader|leader|administrator|administrator|assessment director|sergeant|
|bag lady|homeless|person|person|woman|homeless|shield lady|guardian|
|free throw|shot|shot|goal|shot|shot|wealth throw||
|top round|roast|round|round|round|beef|subject round|rotation|
|fruit juice|beverage|juice|juice|juice|juice|alteration juice|injector|
|yellow fever|disease|disease|disease|isease|disease|tsunami fever|fever|
|spring roll|dish|dish|food|dish|dish|lemon roll|pastry|
|crown gall|disease|disease|disease|disease|disease|ally gall|infection|
|shuttle bus|transport|transport|transport|transportation|transportation|playing bus|track|
|hero worship|admiration|rever|worship|admiration|admiration|interview worship|pastor|
|radio wave|radiation|elect|wave|electromagnetic|wave|miracle wave|wave|
|basketball player|athlete|athlete|person|player|player|drop player|player|
|brain damage|injury|injury|injury|injury|damage|infiltration damage|injury|
|lump sum|payment|lump|sum|sum|payment|capability sum|consolid|
|perfect pitch|hearing|ability|ability|musical|hearing|temperature pitch|pitch|
|chili dog|sandwich|chili|dog|sandwich|burger|line dog|dock|
|onion salt|seasoning|salt|salt|seasoning|protection|shopping salt|protection|
|holding cell|jail|confinement|con|incarceration|incarceration|tale cell|cell|
|private eye|detective|detective|detective|detective|detective|sin eye|eye|
|sausage roll|pastry|sausage|food|pastry|pastry|inquiry roll|roll|
|rabbit fever|disease|fever|fever|fever|fever|queen fever|addiction|

### The residue tree's branches

Qwen's calibrated MEAN answer for a blended residue names a WordNet ancestor of every member compound: 0.1058 (shuffled 0.0017); distinct names 0.2204; most common: , protection, predator, tree, protective, vine, tool, storage, weed, transportation, pest, fern.

