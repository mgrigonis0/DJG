MIKBPM={'Covered In Oil':124,'Caught In The Beat':80,'Calm The Fuck D':126,'At The Count':152,'Day Bird':129,'Hella':126,
'High School Snaps':115,'Drop of Water In':136,'Living In Reverse':120,"Mell's Parade":126,'My Always Mood':140,'Night Owl':129,
'My Luck':113,'Only Instrumental':115,'Nothing Like Capt':111,'Our Ego':122,'Crowd Pleaser':114,'Simple Hop':133,
'The Great':120,'Okiirobo Navigati':150,'23 Estival':110,'Trickertreat':105,'Citylife':125,'Miscellaneous Ou':106,
'Hasdeu':106,'Soveja':94,'Neptun':100,'Teatrul de Vara':110,'BMX Hero':110,'Gibbon':128,
'Deleuze':143,'Intrusion':128,'Barbarian':106,'King of The Kitch':97,'Ocramancer':136,'San Diego Cruisin':128,
'Profi 70s':113,'Venga Bus':128,'Skyroads':128,'Xor':129,'Unexpected Little':126,'Disco High':129,
'Flow 4 Ever':117,'Buenos Aires':155,'Osso':155,'Bust This Bust':131,'Arrepio':155,'Pouca Roupa':155,
'Seguro':155,'Sabido Animal':138,'Sal y Vinagre':155}
CRATE={'Santa Catarina':116,'Ashiko':122,'Susana':124,'Freak Like U Club Mix':134,'I Felt Love':133,'invercargirl':127,'Where The Party At':128,'The Beach':131,'Stab (Original Mix)':125,'Blaze A Blunt':148,'Look Down At Your Feet Below':114,'Matte':134,'Muk FM':124}
def lookup(title):
    for k,v in MIKBPM.items():
        if str(title).lower().startswith(k.lower()[:12]): return v
