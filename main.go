package main

import (
	"bufio"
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
	Poids   []float64
	Biais   float64
	Sortie  float64
	Gradient float64
}

type Couche struct {
	Neurones []Neurone
	Entrees  []float64
}

type ReseauNeurones struct {
	Couches           []Couche
	TauxApprentissage float64
}

// --- 2. Structures du Dataset (Intents) ---

type Intent struct {
	Tag      string   // Le nom de l'intention (e.g., "salutation")
	Patterns []string // Les phrases d'entraînement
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
    // ... [Implémentation des couches Cachée et Sortie omises pour la concision, mais comme avant] ...
	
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
    // ... [Implémentation de Propager omise pour la concision, mais comme avant] ...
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
    // ... [Implémentation de Retropropager omise pour la concision, mais comme avant] ...
	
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

// --- 4. DATASET (Intents.json) ---

// Les données d'entraînement réelles du chatbot
func chargerIntents() []Intent {
	// Nous simulons le chargement à partir d'un fichier JSON
	return []Intent{
		// 1. SALUTATION (Initialisation de la conversation)
		{
			Tag:      "salutation",
			Patterns: []string{
				"Bonjour", "Salut", "Coucou", "Hello", "Comment ça va?", 
				"Yop", "Bonjour ça va?", "J'ai besoin d'aide", "Salut l'ami",
			},
			Responses: []string{
				"Bonjour ! Comment puis-je vous aider aujourd'hui ?", 
				"Salut ! Quel est le but de votre visite ?", 
				"Hello ! Je suis là pour vos questions sur la pizza.",
			},
		},
		
		// 2. REMERCIEMENTS (Fin de tâche ou politesse)
		{
			Tag:      "remerciement",
			Patterns: []string{
				"Merci", "Merci beaucoup", "Je vous remercie", 
				"C'est gentil", "Super, merci", "Merci pour l'aide",
			},
			Responses: []string{
				"Avec plaisir ! N'hésitez pas si vous avez d'autres questions.", 
				"De rien ! Bonne journée.", 
				"Je vous en prie. À bientôt.",
			},
		},
		
		// 3. COMMANDE DE PIZZA (Action principale)
		{
			Tag:      "commande_pizza",
			Patterns: []string{
				"Je veux commander une pizza", "Commander une margarita", 
				"Je commande une pizza", "Une pizza svp", 
				"J'aimerais acheter une quatre saisons", "Je veux passer commande",
			},
			Responses: []string{
				"Quelle taille souhaitez-vous ? (Petite, moyenne, grande)", 
				"D'accord, quel type de pizza et quelle taille ?", 
				"Pour une nouvelle commande ? Je prends votre nom !",
			},
		},
		
		// 4. STATUT DE COMMANDE (Information)
		{
			Tag:      "statut_commande",
			Patterns: []string{
				"Où est ma commande ?", "Statut de ma livraison", 
				"Quand ma pizza arrive-t-elle ?", "Ma commande est-elle prête ?", 
				"Statut de ma commande", "Le livreur est-il en route ?",
			},
			Responses: []string{
				"Pouvez-vous me donner votre numéro de commande ?", 
				"Je vérifie le statut. Quel est votre nom de famille ?",
			},
		},

		// 5. LOCALISATION DU MAGASIN (Information)
		{
			Tag:      "localisation",
			Patterns: []string{
				"Où êtes-vous situés ?", "Quelle est l'adresse du magasin ?", 
				"Quel est le magasin le plus proche ?", "Vos heures d'ouverture",
			},
			Responses: []string{
				"Nous sommes situés au 123 Rue de la Pizzeria. Ouvert de 11h à 23h.", 
				"Notre magasin principal est ouvert tous les jours de 11h à 23h.",
			},
		},
		
		// 6. ADIEU (Fin de conversation)
		{
			Tag:      "adieu",
			Patterns: []string{
				"Au revoir", "À plus", "Ciao", "Merci et au revoir", 
				"Je dois partir", "Bonne journée", "Bye bye",
			},
			Responses: []string{
				"Au revoir ! Revenez vite pour une autre pizza.", 
				"Merci de votre visite et à bientôt.", 
				"Passez une excellente journée !",
			},
		},
	}
}

// --- 5. PRÉTRAITEMENT (Vectorisation) ---

var (
	MotsUniques []string // Le vocabulaire entier (Bag-of-Words)
	TagsIntents []string // Ordre des tags pour le One-Hot Encoding
)

// Crée le vocabulaire (MotsUniques) et la liste des tags (TagsIntents)
func preparerDataset(intents []Intent) (trainData []TrainingPaire) {
	motsTemp := make(map[string]bool)

	// 1. Collecter tous les mots et tous les tags
	for _, intent := range intents {
		TagsIntents = append(TagsIntents, intent.Tag) // Enregistrement de l'ordre
		for _, pattern := range intent.Patterns {
			tokens := strings.FieldsSeq(strings.ToLower(pattern)) // Tokenisation simple
			for token := range tokens {
				// Utiliser un map pour l'unicité
				motsTemp[token] = true
			}
		}
	}

	// 2. Créer le vocabulaire (MotsUniques) à partir du map
	for mot := range motsTemp {
		MotsUniques = append(MotsUniques, mot)
	}
	sort.Strings(MotsUniques) // Trier pour un ordre cohérent

	// 3. Créer les données d'entraînement (Bag-of-Words + One-Hot)
	for i, intent := range intents {
		// Vecteur de sortie (One-Hot Encoding)
		output := make([]float64, len(TagsIntents))
		output[i] = 1.0

		for _, pattern := range intent.Patterns {
			// Vecteur d'entrée (Bag-of-Words)
			input := make([]float64, len(MotsUniques))
			tokens := strings.FieldsSeq(strings.ToLower(pattern))
			
			// Si le mot du pattern est dans le vocabulaire, mettre 1 à son index
			for token := range tokens {
				for j, mot := range MotsUniques {
					if mot == token {
						input[j] = 1.0 // Simple BoW (présent=1)
						break
					}
				}
			}

			trainData = append(trainData, TrainingPaire{
				Entrees: input,
				SortiesAttendues: output,
			})
		}
	}
	return trainData
}

// Convertit une phrase utilisateur en vecteur BoW pour l'inférence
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

// --- 6. INFÉRENCE (Chatbot Core) ---

func obtenirIntention(rn *ReseauNeurones, phrase string, intents []Intent) string {
	// 1. Vectoriser la phrase
	inputVector := textToBoW(phrase)

	// 2. Propager (Inférence)
	probabilities := rn.Propager(inputVector)

	// 3. Déterminer la probabilité maximale
	maxIndex := -1
	maxProb := -1.0
	for i, prob := range probabilities {
		if prob > maxProb {
			maxProb = prob
			maxIndex = i
		}
	}

	// Seuil de confiance (par exemple 75%)
	if maxProb < 0.75 {
		return "inconnu"
	}

	// 4. Retourner le Tag correspondant
	predictedTag := TagsIntents[maxIndex]
	
	// 5. Générer une réponse aléatoire
	for _, intent := range intents {
		if intent.Tag == predictedTag {
			// Choisir une réponse aléatoire
			return intent.Responses[rand.Intn(len(intent.Responses))]
		}
	}

	return "inconnu" // Ne devrait pas arriver si le seuil est dépassé
}

// --- 7. MAIN et Entraînement ---

func main() {
	rand.Seed(time.Now().UnixNano())

	// 1. Charger les données textuelles
	intents := chargerIntents()
	
	// 2. Préparer le Dataset (Vectorisation initiale)
	trainData := preparerDataset(intents)

	fmt.Printf("Vocabulaire (Taille d'Entrée): %d mots\n", len(MotsUniques))
	fmt.Printf("Intentions (Taille de Sortie): %d tags\n", len(TagsIntents))
	fmt.Println("----------------------------------------")

	// 3. Créer et entraîner le Réseau
	tailleEntree := len(MotsUniques)
	tailleSortie := len(TagsIntents)
	tailleCache := int(math.Ceil(float64(tailleEntree+tailleSortie) / 2)) // Règle empirique
	
	rn := CreerReseau(tailleEntree, tailleCache, tailleSortie, 0.05) 

	epochs := 100000 
	for epoch := range epochs {
		sommeErreur := 0.0
		
		for _, paire := range trainData {
			rn.Propager(paire.Entrees)
			rn.Retropropager(paire.SortiesAttendues)
			
			// Calcul de l'erreur
			for i := range paire.SortiesAttendues {
				sommeErreur += math.Pow(paire.SortiesAttendues[i]-rn.Couches[len(rn.Couches)-1].Neurones[i].Sortie, 2)
			}
		}
		
		if epoch%1000 == 0 {
			fmt.Printf("Epoch %d, Erreur (MSE): %.6f\n", epoch, sommeErreur/float64(len(trainData)))
		}
	}
	fmt.Println("\nEntraînement terminé. Chatbot prêt!")

	// 4. BOUCLE D'INTERACTION
	fmt.Println("--- Chatbot Interactif ---")
	scanner := bufio.NewScanner(os.Stdin) // Import bufio et os
	
	for {
		fmt.Print("Vous: ")
		scanner.Scan()
		input := scanner.Text()

		if input == "quitter" {
			break
		}
		
		reponse := obtenirIntention(rn, input, intents)
		fmt.Printf("Bot: %s\n", reponse)
	}
}