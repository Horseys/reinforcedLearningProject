# Rapport de projet d'apprentissage par renforcement
Par Clément Thomas et Maxime Zielinger
Année 2024 - 2025

# Démarche générale

## Tâche demandée

L'objectif principal de ce projet a été de résoudre une série de trois salles avec un objectif défini pour chacune d'elles.

Ces objectifs sont atteints par des agents dont le comportement varie selon le modèle utilisé.

Pour la suite de ce rapport, les salles seront nommées Hangar (salle 1), Entrepôt (salle 2) et Garage (salle 3).

### Description des salles

Dans le hangar, l'agent est placé sur une case aléatoire de la pièce et doit retrouver deux objets (eux aussi placés aléatoirement) avant de se diriger vers la sortie.

L'entrepôt est une zone à nettoyer. L'agent doit donc passer sur chaque case de la salle au moins une fois avant de sortir.

Enfin, l'agent doit trouver une station de recharge dans le garage. Ces stations sont elles aussi placées aléatoirement.

### Choix de réalisation

Pour réaliser ce projet, nous avons décidé de séparer les salles et d'entraîner nos modèles sur chaque salle séparément. Ainsi, il nous sera possible d'apporter une conclusion sur la ou les méthodes fonctionnant le mieux pour chaque salle.

Chaque salle est un tableau de longueur et largeur définie contenant deux obstacles.

Notre implémentation se base sur l'idée qu'un objet à ramasser, une case à nettoyer et une station à trouver sont tous des objectifs.
Par conséquent, ils sont tous traités de la même façon.

# Modèles utilisés

## Single agent model free Qlearning

Notre premier modèle est un Qlearning model free.           
Nous ne lui donnons aucune information sur le monde,    
seulement le tableau et les actions possibles.

Nous avons donc décidé de récompenser l'exploration, la prise des objets, et, pour le hangar, de n'activer la récompense de la sortie qu'une fois les deux objets récupérés.
De cette façon, la case terminale n'est pas un obstacle à la réalisation de la tâche et, si un chemin optimal requiert de passer par celle-ci, il pourra être emprunté par l'agent sans problèmes.
La même logique a été appliquée à l'entrepôt.

Les résultats obtenus montrent un bon apprentissage dans toutes les salles et des résultats particulièrement bons dans le hangar et le garage.
L'entrepôt donne de bons résultats moins souvent. La faute probablement à un grand nombre d'objectifs à atteindre avant de débloquer la sortie.

### Problèmes rencontrés

Nous avons eu beaucoup de problèmes à comprendre comment faire apprendre l'agent.       
Nos courbes d'apprentissages montraient des résultats moins bons en fin d'apprentissage qu'en début, ce qui signifie que la version entraînée donnait de moins bons résultats qu'un déplacement aléatoire.
La raison principale était la non prise en compte des mauvais états et de l'état terminal.      
En donnant une valeur dissuasive aux mauvais états et en considérant l'état terminal comme un état quelconque tant que tous les objets n'ont pas été récupérés, nous avons réussi à obtenir un réel apprentissage et des résultats satisfaisants.

Il peut arriver qu'un test donne un résultat particulièrement mauvais dû à un grand nombre d'aller-retours, et ce, malgré les pénalités appliquées à chaque déplacement. Il s'agit d'un cas relativement peu commun dont nous n'avons pas réussi à identifier la cause.

## Single agent model based value iteration

### Réalisation

Notre deuxième modèle est une value iteration model based.
Son objectif est de planifier le chemin optimal d'après les informations de l'environnement (emplacement des objectifs, position de la sortie, etc).     
Notre solution comprend un nouveau calcul de la politique à chaque déplacement dès qu'un objet a été récupéré.     
Ce modèle donne de bons résultats sur les trois salles, malgré quelques problèmes décris ci-dessous.

### Problèmes rencontrés

Nous ne pouvions pas garder la politique initiale car cette dernière poussait l'agent à rester sur la case de l'objet même après l'avoir récupéré. Une mise à jour est nécessaire afin de donner un nouvel objectif à l'agent.
Nous avons donc ajouté un contrôle du nombre d'objets restant sur le plateau. Quand le nombre d'objets diminue, l'agent recalcule la meilleure trajectoire. Cela fonctionne particulièrement bien pour le hangar et le garage qui n'ont que très peu d'objets.   

L'entrepôt cependant, a mit en évidence un problème de notre première version.     
Notre politique ne se recalculait pas dès que l'objet était récupéré mais faisait un tour de boucle supplémentaire. La conséquence est que la trajectoire restait la même quoi qu'il arrive, par conséquent, l'agent restait souvent bloqué dans un même état indéfiniment.     
La solution que nous avons gardé a été de recalculer la value iteration à chaque tour de boucle à partir du moment où un objet a été récupéré.      
Ce choix serait coûteux en ressources dans un environnement plus grand, et n'est pas idéale car il arrive que l'agent s'arrête parfois pendant un temps sur les cases contenant un objet avant que son chemin soit mit à jour. Cependant, les résultats sont nettement plus stables que notre première version model free.

## Multi agent model free Qlearning (Central Qlearning)

### Réalisation

Notre troisième modèle est une version multi-agent de notre Qlearning.
Il centralise la Qtable, retirant l'indépendance des agents au profit d'une trajectoire optimale par rapport à la position de chaque agent indépendamment des autres.

### Problèmes rencontrés

Chaque agent agit selon la Qtable centrale. Il se peut que les deux agents se suivent et donc qu'un agent rate la majeure partie des récompenses, d'où les écarts de récompense entre les deux agents.

L'autre conséquence se retrouve du côté de la courbe de progression qui trouve son plateau plus bas que pour un Qlearning single agent car deux agents se partagent les récompenses, faisant descendre la moyenne générale.

Nous avons aussi rencontré un problème au niveau de la gestion du point de départ des agents. 
La remise à zéro ne se faisait pas et un seul point de départ était donné pour l'ensemble de l'entraînement et le test.
Ce problème se retrouvait par conséquent aussi sur le Qlearning single agent mais les nouveaux résultats n'ont pas été significativement différents après ce changement par rapport aux précédents.

Enfin, il arrivait que le test tourne indéfiniment. La cause est que l'un des agents ne se déplaçait jamais.
Une solution a été de garder une chance de faire un coup aléatoire de la même façon que durant l'entraînement.
Cette solution n'est pas la meilleure, mais nous n'avons pas réussi à trouver un correctif de la Qtable pour corriger le problème définitivement.

## Multi agent model based value iteraion

### Réalisation

Notre dernier modèle est une version multi agent de notre value iteration
Comme pour le modèle single agent, l'objectif est de planifier un chemin et de le suivre.
Chaque agent suit le même modèle qui se recalcule dès qu'un objectif a été atteint.

### Problèmes rencontrés

L'utilisation de plusieurs agents n'est pas optimale pour la deuxième salle car les deux agents suivent la même politique. 
Cela ne pose cependant pas de problèmes dans le hangar car les deux agents partent de deux endroits différents.

Les modèles multi agents ont aussi posé un problème vis-à-vis des prérequis du garage. 
En effet, chaque agent doit atteindre un objectif différent. Or, les agents suivant la même politique et commençant au même endroit, ils arrivent par conséquent à l'objectif en même temps. Nous devions donc trouver un moyen de n'arrêter que l'un des agents pendant que les autres partent pour les prochains objectifs.

Malheureusement, nous n'avons pas été capables de trouver une solution à ce problème.

# Conclusion

La réalisation de ce projet a mis en évidence des points importants quant à l'utilisation d'apprentissage par renforcement. 
Tout d'abord, nous avons pu prendre conscience de l'importance du choix du modèle à utiliser. Si nous avions à refaire ce projet, nous serions sûrement partis sur des modèles multi-agent avec une politique moins centralisée.

Les modèles single agent nous ont apporté de relativement bons résultats. Ce sont les modèles que nous avons choisi de mettre en avant dans notre fichier bestIA.py qui regroupe les IA qui, de notre constat, donnent les meilleurs résultats.

Ce projet a aussi mis en avant la différence entre modèle free et modèle based. Tandis-qu'un modèle free va demander un grand nombre d'épisodes pour donner des résultats corrects. Un modèle based peut avoir des résultats très bons voir optimaux grâce à la connaissance des transitions et récompenses attribuées, et ce, avec beaucoup moins d'entraînement requit.