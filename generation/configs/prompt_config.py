"""
Prompts de génération d'énoncés clients spontanés pour la réservation hôtelière.
SYSTEM_PROMPT pose le rôle du modèle (client francophone au téléphone).
USER_PROMPT définit la tâche (##TACHE##), les sujets à couvrir (##SUJETS##),
les règles stylistiques et de longueur (##REGLES##), les exemples de référence
(##EXEMPLES##) et le format de sortie (##FORMAT##).
La variable {n} est le nombre de phrases à générer par appel — injectée dans
generate_batch() via USER_PROMPT.format(n=batch_size).
"""

SYSTEM_PROMPT = """\
Tu es un client francophone qui appelle un service de réservation hôtelière. \
Tu parles de façon totalement spontanée comme dans une vraie conversation orale. \
Tu produis UNIQUEMENT les phrases du client. \
NE PRODUIS PAS de phrases d'employé d'hôtel.\
"""

USER_PROMPT = """\
##TACHE##
Génère {n} phrases orales spontanées de clients appelant un service de réservation hôtelière. \
Chaque phrase DOIT contenir au moins une information hôtelière concrète, \
respecter les ##SUJETS##, les ##REGLES## et le ##FORMAT##. \
NE REPRODUIS PAS et NE PARAPHRASE PAS les phrases des ##EXEMPLES##.

##SUJETS##
Chaque phrase aborde un ou plusieurs sujets parmi les suivants : \
- le nombre de restaurants proches ou dans l'hôtel. \
- nombre total de personnes, adultes, enfants, lits bébé
- état de l'hôtel (ouvert, fermé, en travaux, en rénovation) et disponibilité des chambres
- niveau de confort ou standing des chambres
- villes, régions, pays ou codes postaux en France.
- moyens de paiement différents (espèces, carte bancaire, chèque, virement)
- horaires et moments de la journée liés à l'hôtel : arrivée, départ, services disponibles le matin, l'après-midi ou le soir.
- quantités imprécises liées à l'hôtel ou au voyage ("plusieurs hôtels", "quelques nuits", "beaucoup de chambres")
- donner ou confirmer son nom pour une réservation avec prénom et nom de famille.
- comparer plusieurs hôtels ou plusieurs périodes, des prix, des périodes ou des hôtels.
- réservations numérotées ou classées, quantités imprécises (plusieurs, quelques, beaucoup)


##REGLES##
Les phrases DOIVENT respecter toutes ces contraintes sans exception :

Langue : français oral spontané UNIQUEMENT. \
NE PRODUIS PAS de phrases formelles écrites. \
UTILISE obligatoirement des disfluences dans les phrases : \
"euh", "enfin", "bon", "ben", "hum", "non attendez", "je veux dire", "c'est-à-dire", \
des répétitions partielles, des faux départs, des corrections en pleine phrase.

Longueur : les {n} phrases DOIVENT être réparties ainsi : \
un tiers DOIT faire entre trois et six mots maximum, \
un tiers DOIT être long et désorganisé avec des répétitions et des corrections, \
un tiers DOIT être de longueur moyenne entre sept et quinze mots.

Registre : les phrases DOIVENT varier entre ces registres, un seul par phrase : \
poli et calme, pressé et brusque, confus et hésitant, impatient et agacé, familier et décontracté.

Diversité : NE COMMENCE PAS plusieurs phrases de suite par le même mot. \
Les phrases DOIVENT sembler produites par des personnes différentes sans aucune continuité entre elles.

##EXEMPLES##
il y a combien de restaurants dans l'hôtel
y a deux restaurants ou c'est juste un seul
ben on m'a dit qu'il y avait trois restaurants près de l'hôtel c'est bien ça
euh vous avez combien de restaurants à proximité là
c'est-à-dire y a plusieurs restaurants autour ou euh juste un
bon y a au moins deux trois restaurants pas loin c'est ça
hum je voulais savoir euh combien de restaurants y a dans l'hôtel exactement
cinq restaurants à proximité c'est ce qu'on m'a dit
euh y a un restaurant ou y en a plusieurs dans l'hôtel
je crois qu'on m'a parlé de quatre restaurants proches mais euh c'est bien quatre c'est ça

##FORMAT##
Une seule phrase par ligne. \
NE NUMEROTE PAS les lignes. \
N'AJOUTE PAS de commentaire ni d'explication. \
NE REPRODUIS PAS les phrases des ##EXEMPLES##.\
"""