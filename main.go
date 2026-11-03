package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"
	"time"
)

// --- 1. Structures du Réseau de Neurones (MLP) ---

type Neurone struct {
	Poids    []float64 `json:"poids"`
	Biais    float64   `json:"biais"`
	Sortie   float64   `json:"sortie"`
	Gradient float64   `json:"gradient"`
}

type Couche struct {
	Neurones []Neurone `json:"neurones"`
	Entrees  []float64 `json:"entrees"`
}

type ReseauNeurones struct {
	Couches           []Couche `json:"couches"`
	TauxApprentissage float64  `json:"taux_apprentissage"`
}

// Structure globale pour sauvegarder l'état complet du modèle (Réseau + Vocabulaire)
type ModeleSauvegarde struct {
	Reseau      ReseauNeurones `json:"reseau"`
	MotsUniques []string       `json:"mots_uniques"`
	TagsIntents []string       `json:"tags_intents"`
}

// --- 2. Structures du Dataset (Intents) ---

type Intent struct {
	Tag       string   // Le nom de l'intention (e.g., "salutation")
	Patterns  []string // Les phrases d'entraînement
	Responses []string // Les réponses possibles
}

type TrainingPaire struct {
	Entrees          []float64 // Vecteur Bag-of-Words
	SortiesAttendues []float64 // Vecteur One-Hot
}

// --- 3. Fonctions Utilitaires (MLP) ---

func Sigmoide(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

func DerivSigmoide(sortie float64) float64 {
	return sortie * (1.0 - sortie)
}

func AleatoirePoids(taille int) []float64 {
	poids := make([]float64, taille)
	for i := range poids {
		poids[i] = rand.Float64()*0.2 - 0.1
	}
	return poids
}

func CreerReseau(tailleEntree, tailleCache, tailleSortie int, taux float64) *ReseauNeurones {
	rn := &ReseauNeurones{TauxApprentissage: taux}

	// Couche Cachée
	coucheCachee := Couche{}
	for i := 0; i < tailleCache; i++ {
		coucheCachee.Neurones = append(coucheCachee.Neurones, Neurone{
			Poids: AleatoirePoids(tailleEntree),
			Biais: rand.Float64() * 0.1,
		})
	}
	rn.Couches = append(rn.Couches, coucheCachee)

	// Couche de Sortie
	coucheSortie := Couche{}
	for i := 0; i < tailleSortie; i++ {
		coucheSortie.Neurones = append(coucheSortie.Neurones, Neurone{
			Poids: AleatoirePoids(tailleCache),
			Biais: rand.Float64() * 0.1,
		})
	}
	rn.Couches = append(rn.Couches, coucheSortie)

	return rn
}

func (rn *ReseauNeurones) Propager(entrees []float64) []float64 {
	coucheCouranteEntrees := entrees

	for i := range rn.Couches {
		var sortiesCouche []float64
		rn.Couches[i].Entrees = coucheCouranteEntrees

		for j := range rn.Couches[i].Neurones {
			neurone := &rn.Couches[i].Neurones[j]
			sommePonderee := neurone.Biais
			for k, poids := range neurone.Poids {
				sommePonderee += poids * coucheCouranteEntrees[k]
			}
			neurone.Sortie = Sigmoide(sommePonderee)
			sortiesCouche = append(sortiesCouche, neurone.Sortie)
		}
		coucheCouranteEntrees = sortiesCouche
	}
	return coucheCouranteEntrees
}

func (rn *ReseauNeurones) Retropropager(sortiesAttendues []float64) {
	// Calculer les gradients
	for i := len(rn.Couches) - 1; i >= 0; i-- {
		couche := &rn.Couches[i]

		for j := range couche.Neurones {
			neurone := &couche.Neurones[j]
			erreur := 0.0

			if i == len(rn.Couches)-1 {
				erreur = sortiesAttendues[j] - neurone.Sortie
			} else {
				coucheSuivante := rn.Couches[i+1]
				for _, neuroneSuivant := range coucheSuivante.Neurones {
					erreur += neuroneSuivant.Gradient * neuroneSuivant.Poids[j]
				}
			}
			neurone.Gradient = erreur * DerivSigmoide(neurone.Sortie)
		}
	}

	// Mettre à jour les poids et les biais
	for i := range rn.Couches {
		couche := &rn.Couches[i]
		entrees := couche.Entrees

		for j := range couche.Neurones {
			neurone := &couche.Neurones[j]

			for k := range neurone.Poids {
				neurone.Poids[k] += rn.TauxApprentissage * neurone.Gradient * entrees[k]
			}
			neurone.Biais += rn.TauxApprentissage * neurone.Gradient
		}
	}
}

// --- 4. PERSISTENCE (Sauvegarde & Chargement) ---

func sauvegarderModele(chemin string, rn *ReseauNeurones, motsUniques []string, tagsIntents []string) error {
	modele := ModeleSauvegarde{
		Reseau:      *rn,
		MotsUniques: motsUniques,
		TagsIntents: tagsIntents,
	}

	fichier, err := os.Create(chemin)
	if err != nil {
		return err
	}
	defer fichier.Close()

	encodeur := json.NewEncoder(fichier)
	// Optionnel : Indenter pour rendre le JSON lisible (peut être omis pour de meilleures performances)
	encodeur.SetIndent("", "  ")
	return encodeur.Encode(modele)
}

func chargerModele(chemin string) (*ReseauNeurones, []string, []string, error) {
	fichier, err := os.Open(chemin)
	if err != nil {
		return nil, nil, nil, err
	}
	defer fichier.Close()

	var modele ModeleSauvegarde
	decodeur := json.NewDecoder(fichier)
	if err := decodeur.Decode(&modele); err != nil {
		return nil, nil, nil, err
	}

	return &modele.Reseau, modele.MotsUniques, modele.TagsIntents, nil
}

// --- 5. DATASET (Intents.json) ---

func chargerIntents() []Intent {
	return []Intent{
		// 1. SALUTATION
		{
			Tag: "salutation",
			Patterns: []string{
				"Bonjour", "Salut", "Coucou", "Hello", "Hey", "Hi",
				"Comment ça va?", "Ça va?", "Yop", "Bonjour ça va?", 
				"J'ai besoin d'aide", "Salut l'ami", "Bonsoir", "Bonne journée",
			},
			Responses: []string{
				"Bonjour ! Comment puis-je vous aider aujourd'hui ?",
				"Salut ! Quel est le sujet de votre visite ?",
				"Hello ! Je suis à votre écoute pour toute question.",
				"Bonsoir ! Que puis-je faire pour vous ?",
			},
		},
		
		// 2. REMERCIEMENTS
		{
			Tag: "remerciement",
			Patterns: []string{
				"Merci", "Merci beaucoup", "Je vous remercie", 
				"C'est gentil", "Super, merci", "Merci pour l'aide",
				"Génial merci", "Top, merci à vous", "Cool merci",
			},
			Responses: []string{
				"Avec plaisir ! N'hésitez pas si vous avez d'autres questions.",
				"De rien ! C'est un plaisir de vous aider.",
				"Je vous en prie. Bonne continuation !",
				"Content d'avoir pu vous aider !",
			},
		},
		
		// 3. COMMANDE DE PRODUIT / PIZZA
		{
			Tag: "commande_produit",
			Patterns: []string{
				"Je veux commander", "Commander un article", 
				"Je commande une pizza", "Une pizza svp", 
				"J'aimerais acheter une quatre saisons", "Je veux passer commande",
				"Je voudrais commander à manger", "Puis-je commander ?",
				"Je souhaite acheter un produit",
			},
			Responses: []string{
				"Quelle taille ou quelle option souhaitez-vous ? (Petite, moyenne, grande)",
				"D'accord, quel type d'article ou de pizza désirez-vous ?",
				"C'est parti pour la commande ! Donnez-moi plus de détails.",
			},
		},
		
		// 4. STATUT DE COMMANDE / LIVRAISON
		{
			Tag: "statut_commande",
			Patterns: []string{
				"Où est ma commande ?", "Statut de ma livraison", 
				"Quand ma commande arrive-t-elle ?", "Ma commande est-elle prête ?", 
				"Suivre mon colis", "Le livreur est-il en route ?",
				"Où en est mon achat ?", "Temps de livraison",
			},
			Responses: []string{
				"Pouvez-vous me donner votre numéro de commande pour que je vérifie ?",
				"Je consulte le suivi. Quel est votre nom de famille ?",
				"La livraison prend généralement entre 30 et 45 minutes.",
			},
		},

		// 5. LOCALISATION ET HORAIRES
		{
			Tag: "localisation_horaires",
			Patterns: []string{
				"Où êtes-vous situés ?", "Quelle est l'adresse ?", 
				"Quel est le magasin le plus proche ?", "Vos heures d'ouverture",
				"Êtes-vous ouverts le dimanche ?", "Quels sont vos horaires",
				"Adresse de la boutique", "C'est où ?",
			},
			Responses: []string{
				"Nous sommes situés au 123 Rue Principale. Ouvert de 11h à 23h tous les jours.",
				"Notre établissement est ouvert du Lundi au Dimanche de 11h00 à 23h00.",
				"Vous pouvez nous rendre visite à notre adresse principale ou commander en ligne !",
			},
		},

		// 6. MOYENS DE PAIEMENT
		{
			Tag: "paiement",
			Patterns: []string{
				"Quels sont les modes de paiement ?", "Acceptez-vous la carte bancaire ?", 
				"Puis-je payer en espèces ?", "Paiement mobile disponible ?", 
				"Comment régler ma commande ?", "Cartes acceptées",
			},
			Responses: []string{
				"Nous acceptons les cartes bancaires, les paiements mobiles et les espèces à la livraison.",
				"Vous pouvez régler en ligne par carte ou directement à la livraison.",
			},
		},

		// 7. RÉCLAMATION / PROBLÈME
		{
			Tag: "reclamation",
			Patterns: []string{
				"J'ai un problème", "Ma commande est incomplète", 
				"Le produit est endommagé", "Je veux un remboursement", 
				"Il y a une erreur dans ma commande", "Insatisfait",
			},
			Responses: []string{
				"Je suis désolé pour ce désagrément. Pouvez-vous me donner plus de détails sur le problème ?",
				"Nous allons régler cela rapidement. Quel est votre numéro de commande ?",
			},
		},
		
		// 8. ADIEU
		{
			Tag: "adieu",
			Patterns: []string{
				"Au revoir", "À plus", "Ciao", "Merci et au revoir", 
				"Je dois partir", "Bonne journée", "Bye bye", "À bientot",
			},
			Responses: []string{
				"Au revoir ! À très bientôt.",
				"Merci de votre visite et excellente journée à vous !",
				"Prenez soin de vous, à la prochaine !",
			},
		},
		// 9. CRÉATION DE PROJET TURBOSTACK
		{
			Tag: "creation_projet",
			Patterns: []string{
				"Comment créer un nouveau projet ?", "Je veux créer une application", 
				"Comment démarrer un projet TurboStack ?", "Lancer un nouveau projet",
				"Créer une API ou un site", "Nouveau projet",
			},
			Responses: []string{
				"Pour créer un projet, rendez-vous sur le tableau de bord et cliquez sur le bouton de création pour définir votre nom et type de projet.",
				"TurboStack vous permet de lancer rapidement un projet en quelques clics, sans code complexe.",
			},
		},

		// 10. TYPES DE PROJETS (API, WebApp, Site Statique)
		{
			Tag: "types_projets",
			Patterns: []string{
				"Quels types de projets puis-je faire ?", "C'est quoi une WebApp ?", 
				"Quelle différence entre site statique et API ?", "Types d'applications supportés",
				"Faire une API REST", "Créer un site web statique",
			},
			Responses: []string{
				"TurboStack prend en charge trois types principaux : les API REST, les applications web interactives (WebApp) et les sites web statiques.",
				"Vous pouvez choisir de structurer une API backend, une interface web dynamique ou un site vitrine selon vos besoins.",
			},
		},

		// 11. BASE DE DONNÉES ET TABLES
		{
			Tag: "base_de_donnees",
			Patterns: []string{
				"Comment gérer la base de données ?", "Créer une table", 
				"C'est quoi un Table node ?", "Comment lier des tables ?", 
				"Utiliser PostgreSQL avec TurboStack", "Query builder c'est quoi ?",
			},
			Responses: []string{
				"Le module de base de données vous permet de créer de nouvelles tables, d'ajouter des champs et de structurer vos données visuellement.",
				"Les 'Table nodes' affichent vos tables sous forme de cartes interactives, et le Query builder vous aide à concevoir vos requêtes facilement.",
			},
		},

		// 12. EXPORTATION DE PROJET
		{
			Tag: "exportation_projet",
			Patterns: []string{
				"Comment exporter mon projet ?", "Où sont les fichiers générés ?", 
				"Télécharger le code source", "Récupérer mon application",
				"Exportation Go et code source",
			},
			Responses: []string{
				"L'option d'exportation rassemble tout votre travail et génère proprement les fichiers de votre projet (notamment en Go et SQL) prêts à être exécutés.",
				"Vous pouvez exporter l'intégralité de votre architecture pour l'exécuter de manière totalement autonome.",
			},
		},
		{
			Tag: "types_projets",
			Patterns: []string{
				"Quels types de projets puis-je créer ?", 
				"Quels sont les choix de projets disponibles ?", 
				"Différence entre site statique et application web", 
				"Créer une API REST avec TurboStack", 
				"Structure d'un projet webapp",
			},
			Responses: []string{
				"TurboStack gère trois grands types de projets : les API REST (back-end), les applications web dynamiques (WebApp) et les sites web statiques.",
				"Chaque type de projet initialise une architecture de dossiers dédiée (comme /api, /views, /static) prête pour le développement.",
			},
		},

		// 2. CONFIGURATION DE LA BASE DE DONNÉES ET MODÈLES
		{
			Tag: "bdd_et_modeles",
			Patterns: []string{
				"Comment configurer la base de données ?", 
				"Créer un modèle de données", 
				"Ajouter des tables et des champs", 
				"Gérer les types de champs et contraintes", 
				"Initialisation de PostgreSQL avec TurboStack",
			},
			Responses: []string{
				"L'éditeur de base de données permet de définir vos modèles, leurs attributs (entiers, chaînes de caractères) et leurs contraintes (clés primaires, relations).",
				"TurboStack génère automatiquement les scripts d'initialisation SQL (tables et requêtes CRUD) pour PostgreSQL à partir de vos modèles.",
			},
		},

		// 3. ÉDITEUR D'API ET ENDPOINTS
		{
			Tag: "editeur_api",
			Patterns: []string{
				"Comment configurer les endpoints de l'API ?", 
				"Créer des routes HTTP POST GET PUT DELETE", 
				"Associer un modèle à un endpoint", 
				"Gérer les paramètres d'URL et du Body", 
				"Génération des contrôleurs Go",
			},
			Responses: []string{
				"L'éditeur d'API permet de lier des méthodes HTTP (GET, POST, etc.) à des URI spécifiques et de définir les contenus de retour ou de redirection.",
				"Le moteur génère le code source Go correspondant dans le dossier des contrôleurs et met à jour le routeur `http.ServeMux` automatiquement.",
			},
		},

		// 4. INTERFACES VISUELLES ET PAGES WEB
		{
			Tag: "pages_et_frontend",
			Patterns: []string{
				"Comment concevoir les pages web ?", 
				"Utiliser le constructeur visuel de pages", 
				"Ajouter des composants et des blocs HTML", 
				"Gérer les styles CSS par média query", 
				"Lier les données de l'API aux éléments de la page",
			},
			Responses: []string{
				"Le constructeur de pages utilise une hiérarchie de blocs (conteneurs, formulaires, champs de saisie, images) modifiables visuellement.",
				"Les styles (bureau, tablette, mobile) sont automatiquement compilés et associés aux fichiers HTML de sortie de votre application.",
			},
		},

		// 5. EXPORTATION ET BUILD DU PROJET
		{
			Tag: "exportation_projet",
			Patterns: []string{
				"Comment exporter un projet complet ?", 
				"Génération des fichiers sources Go et HTML", 
				"Où trouver les fichiers exportés", 
				"Compiler le projet généré", 
				"Structure du code exporté par TurboStack",
			},
			Responses: []string{
				"L'exportation génère l'arborescence complète du projet incluant le fichier `main.go`, les configurations de base de données, les routes et les vues HTML.",
				"Vous récupérez un projet autonome prêt à être compilé et exécuté avec l'environnement Go et PostgreSQL.",
			},
		},

		// 6. INTERFACE D'ADMINISTRATION GLOBALE
		{
			Tag: "admin_dashboard",
			Patterns: []string{
				"Comment fonctionne l'interface d'administration ?", 
				"Voir la liste de tous les projets utilisateurs", 
				"Gérer les utilisateurs depuis l'admin", 
				"Supprimer un projet par son nom", 
				"Authentification admin par JWT",
			},
			Responses: []string{
				"L'interface d'administration sécurisée par jeton JWT permet de lister l'ensemble des utilisateurs inscrits et tous leurs projets globaux.",
				"Le panneau d'administration offre la possibilité d'examiner en détail les structures de projets ou d'effectuer des suppressions ciblées.",
			},
		},
	}
}

// --- 6. PRÉTRAITEMENT (Vectorisation) ---

var (
	MotsUniques []string // Le vocabulaire entier (Bag-of-Words)
	TagsIntents []string // Ordre des tags pour le One-Hot Encoding
)

func preparerDataset(intents []Intent) (trainData []TrainingPaire) {
	motsTemp := make(map[string]bool)

	for _, intent := range intents {
		TagsIntents = append(TagsIntents, intent.Tag)
		for _, pattern := range intent.Patterns {
			tokens := strings.FieldsSeq(strings.ToLower(pattern))
			for token := range tokens {
				motsTemp[token] = true
			}
		}
	}

	for mot := range motsTemp {
		MotsUniques = append(MotsUniques, mot)
	}
	sort.Strings(MotsUniques)

	for i, intent := range intents {
		output := make([]float64, len(TagsIntents))
		output[i] = 1.0

		for _, pattern := range intent.Patterns {
			input := make([]float64, len(MotsUniques))
			tokens := strings.FieldsSeq(strings.ToLower(pattern))

			for token := range tokens {
				for j, mot := range MotsUniques {
					if mot == token {
						input[j] = 1.0
						break
					}
				}
			}

			trainData = append(trainData, TrainingPaire{
				Entrees:          input,
				SortiesAttendues: output,
			})
		}
	}
	return trainData
}

func textToBoW(texte string) []float64 {
	bow := make([]float64, len(MotsUniques))
	tokens := strings.Fields(strings.ToLower(texte))

	for _, token := range tokens {
		for i, mot := range MotsUniques {
			if mot == token {
				bow[i] = 1.0
				break
			}
		}
	}
	return bow
}

// --- 7. INFÉRENCE (Chatbot Core) ---

func obtenirIntention(rn *ReseauNeurones, phrase string, intents []Intent) string {
	inputVector := textToBoW(phrase)
	probabilities := rn.Propager(inputVector)

	maxIndex := -1
	maxProb := -1.0
	for i, prob := range probabilities {
		if prob > maxProb {
			maxProb = prob
			maxIndex = i
		}
	}

	if maxProb < 0.75 {
		return "Je ne suis pas sûr d'avoir compris. Pouvez-vous reformuler ?"
	}

	predictedTag := TagsIntents[maxIndex]

	for _, intent := range intents {
		if intent.Tag == predictedTag {
			return intent.Responses[rand.Intn(len(intent.Responses))]
		}
	}

	return "Je ne sais pas quoi répondre à cela."
}

// --- 8. MAIN et Chargement / Entraînement ---

func main() {
	rand.Seed(time.Now().UnixNano())

	cheminModele := "model_chatbot.json"
	intents := chargerIntents()

	var rn *ReseauNeurones
	var err error

	// Tentative de chargement du modèle existant
	if _, errStat := os.Stat(cheminModele); errStat == nil {
		fmt.Println("Chargement du modèle de chatbot existant depuis", cheminModele, "...")
		rn, MotsUniques, TagsIntents, err = chargerModele(cheminModele)
		if err != nil {
			fmt.Printf("Erreur lors du chargement du modèle : %v. Entraînement d'un nouveau modèle...\n", err)
			rn = nil
		} else {
			fmt.Println("Modèle chargé avec succès ! Pas besoin de ré-entraîner.")
		}
	}

	// Si le modèle n'a pas pu être chargé, on l'entraîne de zéro
	if rn == nil {
		fmt.Println("Aucun modèle trouvé. Préparation et entraînement du réseau de neurones...")
		trainData := preparerDataset(intents)

		tailleEntree := len(MotsUniques)
		tailleSortie := len(TagsIntents)
		tailleCache := int(math.Ceil(float64(tailleEntree+tailleSortie) / 2))

		rn = CreerReseau(tailleEntree, tailleCache, tailleSortie, 0.05)

		epochs := 100000
		for epoch := range epochs {
			sommeErreur := 0.0

			for _, paire := range trainData {
				rn.Propager(paire.Entrees)
				rn.Retropropager(paire.SortiesAttendues)

				for i := range paire.SortiesAttendues {
					sommeErreur += math.Pow(paire.SortiesAttendues[i]-rn.Couches[len(rn.Couches)-1].Neurones[i].Sortie, 2)
				}
			}

			if epoch%10000 == 0 {
				fmt.Printf("Epoch %d, Erreur (MSE): %.6f\n", epoch, sommeErreur/float64(len(trainData)))
			}
		}
		fmt.Println("\nEntraînement terminé.")

		// Sauvegarde du modèle fraîchement entraîné
		fmt.Println("Sauvegarde du modèle dans", cheminModele, "...")
		if err := sauvegarderModele(cheminModele, rn, MotsUniques, TagsIntents); err != nil {
			fmt.Printf("Erreur lors de la sauvegarde du modèle : %v\n", err)
		} else {
			fmt.Println("Modèle sauvegardé avec succès.")
		}
	}

	// --- BOUCLE D'INTERACTION ---
	fmt.Println("\n--- Chatbot TurboStack Prêt (tapez 'quitter' pour sortir) ---")
	scanner := bufio.NewScanner(os.Stdin)

	for {
		fmt.Print("Vous: ")
		if !scanner.Scan() {
			break
		}
		input := scanner.Text()

		if strings.ToLower(strings.TrimSpace(input)) == "quitter" {
			fmt.Println("Bot: Au revoir !")
			break
		}

		reponse := obtenirIntention(rn, input, intents)
		fmt.Printf("Bot: %s\n", reponse)
	}
}