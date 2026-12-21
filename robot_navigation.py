#!/usr/bin/env python3
"""
Mini projet TP - THEME 2 : Navigation intelligente d'un robot dans un environnement dynamique
Version 3D : vue en perspective isométrique, rotative, dessinée avec Tkinter (aucune installation).

Niveau 1 : recherche d'un chemin (obstacles fixes) + chemin affiché en ligne rouge
Niveau 2 : obstacles qui apparaissent / disparaissent pendant le trajet -> replanification
Niveau 3 : plus court chemin sous contrainte de temps (A* borné + repli A* pondéré) + comparaison

Lancer :  python robot_navigation_3d.py

Commandes :
  - Clic gauche / glisser : poser ou retirer des blocs (mode "Obstacle"), ou placer départ / arrivée
  - Clic droit + glisser  : faire tourner la vue (ou curseur "Rotation")
  - Curseur "Inclinaison" : changer la hauteur de la caméra
"""
import heapq
import math
import random
import time
import tkinter as tk
from collections import deque
from collections import namedtuple
from tkinter import messagebox, ttk

DEPLACEMENTS = [(1, 0), (-1, 0), (0, 1), (0, -1)]            # 4 directions
Resultat = namedtuple("Resultat", "chemin visitees duree_ms etat")   # etat : trouve / approx / aucun
METHODES = ["A*", "Dijkstra", "BFS", "A* pondéré"]


# --------------------------------------------------------------------------- #
#  Modèle : terrain et algorithmes de recherche
# --------------------------------------------------------------------------- #
class Terrain:
    def __init__(self, lignes, colonnes):
        self.lignes, self.colonnes = lignes, colonnes
        self.obstacles = set()

    def est_libre(self, case):
        l, c = case
        return 0 <= l < self.lignes and 0 <= c < self.colonnes and case not in self.obstacles

    def voisines(self, case):
        l, c = case
        for dl, dc in DEPLACEMENTS:
            suivante = (l + dl, c + dc)
            if self.est_libre(suivante):
                yield suivante


def reconstruire_chemin(parents, cible):
    chemin, courante = [], cible
    while courante is not None:
        chemin.append(courante)
        courante = parents[courante]
    return chemin[::-1]


def parcours_largeur(terrain, depart, arrivee, echeance=None):
    """BFS. Renvoie (chemin, cases visitées, temps dépassé ?)."""
    file_attente, parents, visitees = deque([depart]), {depart: None}, set()
    while file_attente:
        if echeance and time.perf_counter() > echeance:
            return None, visitees, True
        courante = file_attente.popleft()
        visitees.add(courante)
        if courante == arrivee:
            return reconstruire_chemin(parents, arrivee), visitees, False
        for v in terrain.voisines(courante):
            if v not in parents:
                parents[v] = courante
                file_attente.append(v)
    return None, visitees, False


def recherche_astar(terrain, depart, arrivee, poids=1.0, echeance=None):
    """poids=0 -> Dijkstra ; poids=1 -> A* (optimal) ; poids>1 -> A* pondéré (rapide, non optimal)."""
    def heuristique(case):
        return poids * (abs(case[0] - arrivee[0]) + abs(case[1] - arrivee[1]))

    tas = [(heuristique(depart), 0, depart)]
    cout_g, parents, fermees = {depart: 0}, {depart: None}, set()
    while tas:
        if echeance and time.perf_counter() > echeance:
            return None, fermees, True
        _, g_courant, courante = heapq.heappop(tas)
        if courante in fermees:
            continue
        fermees.add(courante)
        if courante == arrivee:
            return reconstruire_chemin(parents, arrivee), fermees, False
        for v in terrain.voisines(courante):
            nouveau_g = g_courant + 1
            if nouveau_g < cout_g.get(v, 1e18):
                cout_g[v] = nouveau_g
                parents[v] = courante
                heapq.heappush(tas, (nouveau_g + heuristique(v), nouveau_g, v))
    return None, fermees, False


def calculer_itineraire(terrain, depart, arrivee, methode="A*", budget_ms=None):
    """Lance la méthode choisie. Si le budget (niveau 3) est dépassé -> repli sur A* pondéré."""
    debut = time.perf_counter()
    echeance = debut + budget_ms / 1000 if budget_ms else None
    if methode == "BFS":
        chemin, visitees, depasse = parcours_largeur(terrain, depart, arrivee, echeance)
    else:
        poids = {"Dijkstra": 0.0, "A*": 1.0, "A* pondéré": 3.0}[methode]
        chemin, visitees, depasse = recherche_astar(terrain, depart, arrivee, poids, echeance)
    etat = "trouve"
    if depasse:
        chemin, visitees_2, _ = recherche_astar(terrain, depart, arrivee, 3.0)
        visitees = visitees | visitees_2
        etat = "approx"
    if chemin is None:
        etat = "aucun"
    return Resultat(chemin, visitees, (time.perf_counter() - debut) * 1000, etat)


# --------------------------------------------------------------------------- #
#  Interface 3D (projection isométrique faite à la main)
# --------------------------------------------------------------------------- #
class FenetreRobot3D:
    LARGEUR, HAUTEUR = 880, 660

    def __init__(self, racine):
        self.racine = racine
        racine.title("Robot Nav 3D - environnement dynamique")
        self.largeur, self.hauteur = self.LARGEUR, self.HAUTEUR
        self.terrain = Terrain(20, 20)
        self.depart, self.arrivee = (1, 1), (18, 18)
        self.position = self.depart
        self.depuis, self.progres = self.depart, 1.0          # animation de marche entre deux cases
        self.cap_visuel = self.cap_cible = math.atan2(self.arrivee[0] - self.depart[0],
                                                      self.arrivee[1] - self.depart[1])
        self.id_anim, self.debut_anim, self.duree_anim = None, 0.0, 0.1
        self.itineraire, self.visitees = [], set()
        self.dernier = Resultat(None, set(), 0.0, "aucun")
        self.en_cours = False
        self.modifie = False
        self.valeur_pinceau = None
        self.x_rotation = 0
        self.nb_replanifs = self.nb_pas = 0
        self.cumul_replanif_ms = 0.0

        self.niveau = tk.IntVar(value=1)
        self.methode = tk.StringVar(value="A*")
        self.mode_clic = tk.StringVar(value="obs")
        self.budget_ms = tk.IntVar(value=50)
        self.delai_ms = tk.DoubleVar(value=90)
        self.proba_chgt = tk.DoubleVar(value=30)
        self.densite = tk.IntVar(value=20)
        self.taille = tk.IntVar(value=20)
        self.afficher_visitees = tk.BooleanVar(value=True)
        self.angle_deg = tk.DoubleVar(value=40)
        self.inclinaison = tk.DoubleVar(value=55)

        self.appliquer_style()
        self.construire_interface()
        self.obstacles_aleatoires()

    # ---------- style ----------
    PALETTE = {"fond": "#0b1220", "panneau": "#111a2e", "carte": "#18233d", "bord": "#26354f",
               "texte": "#e5edf8", "doux": "#8fa3c0", "accent": "#38bdf8",
               "ok": "#22c55e", "warn": "#f59e0b", "err": "#ef4444"}
    DESCRIPTIONS = {
        1: "Obstacles fixes : le robot trouve un chemin et le suit.",
        2: "Des blocs apparaissent ou disparaissent en route : le robot replanifie si son chemin est bloqué.",
        3: "Plus court chemin avec budget de temps : recalcul à chaque changement, repli sur A* pondéré si le temps est dépassé.",
    }

    def appliquer_style(self):
        P = self.PALETTE
        self.racine.configure(bg=P["fond"])
        self.racine.option_add("*TCombobox*Listbox.background", P["carte"])
        self.racine.option_add("*TCombobox*Listbox.foreground", P["texte"])
        self.racine.option_add("*TCombobox*Listbox.selectBackground", "#0369a1")
        self.racine.option_add("*TCombobox*Listbox.font", ("Segoe UI", 10))
        st = ttk.Style()
        st.theme_use("clam")
        st.configure(".", background=P["panneau"], foreground=P["texte"], fieldbackground=P["carte"],
                     bordercolor=P["bord"], lightcolor=P["bord"], darkcolor=P["bord"],
                     font=("Segoe UI", 10))
        st.configure("TFrame", background=P["panneau"])
        st.configure("Carte.TFrame", background=P["carte"])
        st.configure("TLabel", background=P["panneau"], foreground=P["texte"])
        st.configure("Titre.TLabel", font=("Segoe UI Semibold", 16), foreground=P["accent"])
        st.configure("Doux.TLabel", foreground=P["doux"], font=("Segoe UI", 9))
        st.configure("C.TLabel", background=P["carte"])
        st.configure("CDoux.TLabel", background=P["carte"], foreground=P["doux"], font=("Segoe UI", 9))
        st.configure("CSection.TLabel", background=P["carte"], foreground=P["accent"],
                     font=("Segoe UI Semibold", 8))
        st.configure("Valeur.TLabel", background=P["carte"], font=("Segoe UI Semibold", 12))
        st.configure("TNotebook", background=P["panneau"], borderwidth=0, tabmargins=(0, 0, 0, 0))
        st.configure("TNotebook.Tab", background=P["fond"], foreground=P["doux"], padding=(16, 8),
                     borderwidth=0, font=("Segoe UI Semibold", 10))
        st.map("TNotebook.Tab", background=[("selected", P["carte"])],
               foreground=[("selected", P["accent"])])
        st.configure("TCheckbutton", background=P["carte"], foreground=P["texte"])
        st.map("TCheckbutton", background=[("active", P["carte"])])
        st.configure("TCombobox", fieldbackground=P["bord"], background=P["bord"], foreground=P["texte"],
                     arrowcolor=P["texte"], bordercolor=P["bord"], padding=4)
        st.map("TCombobox", fieldbackground=[("readonly", P["bord"])],
               foreground=[("readonly", P["texte"])])
        st.configure("TSpinbox", fieldbackground=P["bord"], background=P["bord"], foreground=P["texte"],
                     arrowcolor=P["texte"], bordercolor=P["bord"], padding=3)
        st.configure("Horizontal.TScale", background=P["carte"], troughcolor=P["bord"],
                     bordercolor=P["carte"], lightcolor=P["accent"], darkcolor=P["accent"])
        st.map("Horizontal.TScale", background=[("active", P["accent"])])
        st.configure("Action.TButton", background=P["ok"], foreground="#052e14", borderwidth=0,
                     padding=11, font=("Segoe UI Semibold", 12))
        st.map("Action.TButton", background=[("active", "#4ade80")])
        st.configure("Pause.TButton", background=P["warn"], foreground="#2b1a02", borderwidth=0,
                     padding=11, font=("Segoe UI Semibold", 12))
        st.map("Pause.TButton", background=[("active", "#fbbf24")])
        st.configure("Second.TButton", background=P["bord"], foreground=P["texte"], borderwidth=0,
                     padding=8, font=("Segoe UI Semibold", 9))
        st.map("Second.TButton", background=[("active", "#35496b")])
        st.configure("Treeview", background=P["carte"], fieldbackground=P["carte"],
                     foreground=P["texte"], rowheight=28, borderwidth=0)
        st.configure("Treeview.Heading", background=P["bord"], foreground=P["accent"],
                     font=("Segoe UI Semibold", 10), borderwidth=0)
        st.map("Treeview", background=[("selected", "#0369a1")])

    # ---------- composants réutilisables ----------
    def section(self, parent, texte, premier=False):
        ttk.Label(parent, text=texte, style="CSection.TLabel").pack(anchor="w", pady=(0 if premier else 14, 5))

    def segmente(self, parent, variable, options, commande=None):
        """Boutons à bascule alignés (comme un sélecteur segmenté)."""
        P = self.PALETTE
        cadre = tk.Frame(parent, bg=P["carte"])
        for i, (texte, valeur) in enumerate(options):
            tk.Radiobutton(cadre, text=texte, value=valeur, variable=variable, command=commande,
                           indicatoron=0, bg=P["bord"], fg=P["texte"], selectcolor="#0369a1",
                           activebackground="#35496b", activeforeground=P["texte"], relief="flat",
                           bd=0, padx=6, pady=8, cursor="hand2",
                           font=("Segoe UI Semibold", 9)).grid(row=0, column=i, sticky="ew",
                                                                padx=(0 if i == 0 else 2, 0))
            cadre.columnconfigure(i, weight=1, uniform="seg")
        return cadre

    def curseur(self, parent, titre, variable, mini, maxi, unite="", commande=None, premier=False):
        """Curseur avec sa valeur affichée à droite."""
        P = self.PALETTE
        ligne = ttk.Frame(parent, style="Carte.TFrame")
        ligne.pack(fill="x", pady=(0 if premier else 10, 2))
        ttk.Label(ligne, text=titre, style="CDoux.TLabel").pack(side="left")
        valeur = tk.Label(ligne, bg=P["carte"], fg=P["accent"], font=("Segoe UI Semibold", 9))
        valeur.pack(side="right")
        maj = lambda *_: valeur.config(text=f"{variable.get():.0f}{unite}")
        variable.trace_add("write", maj)
        maj()
        ttk.Scale(parent, from_=mini, to=maxi, variable=variable, orient="horizontal",
                  command=(lambda v: commande()) if commande else None).pack(fill="x")

    # ---------- interface ----------
    def construire_interface(self):
        P = self.PALETTE
        self.racine.columnconfigure(0, weight=1)
        self.racine.rowconfigure(0, weight=1)
        self.cv = tk.Canvas(self.racine, width=self.largeur, height=self.hauteur, bg=P["fond"],
                            highlightthickness=0)
        self.cv.grid(row=0, column=0, sticky="nsew")
        self.cv.bind("<Button-1>", self.au_clic)
        self.cv.bind("<B1-Motion>", self.au_glisser)
        self.cv.bind("<Configure>", self.au_redimensionnement)
        for b in ("2", "3"):
            self.cv.bind(f"<ButtonPress-{b}>", self.debut_rotation)
            self.cv.bind(f"<B{b}-Motion>", self.rotation_souris)

        panneau = ttk.Frame(self.racine, padding=14)
        panneau.grid(row=0, column=1, sticky="ns")

        # --- en-tête + légende
        ttk.Label(panneau, text="🤖  Robot Nav 3D", style="Titre.TLabel").pack(anchor="w")
        ttk.Label(panneau, text="Navigation dans un environnement dynamique", style="Doux.TLabel").pack(anchor="w")
        legende = tk.Frame(panneau, bg=P["panneau"])
        legende.pack(anchor="w", pady=(6, 12))
        for couleur, nom in [("#38bdf8", "Robot"), ("#4ade80", "Arrivée"),
                             ("#94a3b8", "Obstacle"), ("#f43f5e", "Chemin")]:
            tk.Label(legende, text="●", fg=couleur, bg=P["panneau"], font=("Segoe UI", 11)).pack(side="left")
            tk.Label(legende, text=nom + "   ", fg=P["doux"], bg=P["panneau"],
                     font=("Segoe UI", 9)).pack(side="left")

        # --- onglets
        onglets = ttk.Notebook(panneau)
        onglets.pack(fill="x")
        mission = ttk.Frame(onglets, style="Carte.TFrame", padding=14)
        vue = ttk.Frame(onglets, style="Carte.TFrame", padding=14)
        terrain = ttk.Frame(onglets, style="Carte.TFrame", padding=14)
        onglets.add(mission, text="Mission")
        onglets.add(vue, text="Vue 3D")
        onglets.add(terrain, text="Terrain")

        # Onglet Mission
        self.section(mission, "NIVEAU", premier=True)
        self.segmente(mission, self.niveau, [("1 · Facile", 1), ("2 · Moyen", 2), ("3 · Difficile", 3)],
                      self.au_changement_niveau).pack(fill="x")
        self.desc_niveau = tk.StringVar()
        ttk.Label(mission, textvariable=self.desc_niveau, style="CDoux.TLabel", wraplength=300,
                  justify="left").pack(anchor="w", pady=(8, 0))
        self.section(mission, "ALGORITHME")
        ligne = ttk.Frame(mission, style="Carte.TFrame")
        ligne.pack(fill="x")
        liste = ttk.Combobox(ligne, textvariable=self.methode, values=METHODES, state="readonly", width=12)
        liste.pack(side="left")
        liste.bind("<<ComboboxSelected>>", lambda e: self.rafraichir_apres_edition())
        ttk.Label(ligne, text="Budget", style="CDoux.TLabel").pack(side="left", padx=(14, 4))
        ttk.Spinbox(ligne, from_=1, to=2000, textvariable=self.budget_ms, width=5).pack(side="left")
        ttk.Label(ligne, text="ms", style="CDoux.TLabel").pack(side="left", padx=(4, 0))
        self.section(mission, "CLIC GAUCHE SUR LA SCÈNE")
        self.segmente(mission, self.mode_clic, [("🧱 Obstacle", "obs"), ("🤖 Départ", "depart"),
                                                ("🏁 Arrivée", "arrivee")]).pack(fill="x")
        self.section(mission, "DYNAMISME (NIVEAUX 2-3)")
        self.curseur(mission, "Probabilité de changement / pas", self.proba_chgt, 0, 100, " %", premier=True)

        # Onglet Vue 3D
        self.section(vue, "CAMÉRA", premier=True)
        self.curseur(vue, "Rotation", self.angle_deg, 0, 360, "°", self.redessiner, premier=True)
        self.curseur(vue, "Inclinaison", self.inclinaison, 20, 85, "°", self.redessiner)
        self.section(vue, "ANIMATION")
        self.curseur(vue, "Délai entre les pas", self.delai_ms, 10, 500, " ms", premier=True)
        self.section(vue, "AFFICHAGE")
        ttk.Checkbutton(vue, text="Montrer les cases explorées", variable=self.afficher_visitees,
                        command=self.redessiner).pack(anchor="w")
        ttk.Label(vue, text="Astuce : clic droit + glisser sur la scène pour faire tourner la vue.",
                  style="CDoux.TLabel", wraplength=300, justify="left").pack(anchor="w", pady=(14, 0))

        # Onglet Terrain
        self.section(terrain, "DIMENSION", premier=True)
        l1 = ttk.Frame(terrain, style="Carte.TFrame")
        l1.pack(fill="x")
        ttk.Label(l1, text="Taille", style="CDoux.TLabel").pack(side="left")
        ttk.Spinbox(l1, from_=5, to=40, textvariable=self.taille, width=5).pack(side="left", padx=8)
        ttk.Button(l1, text="Appliquer", style="Second.TButton", command=self.appliquer_taille).pack(side="left")
        self.section(terrain, "OBSTACLES")
        l2 = ttk.Frame(terrain, style="Carte.TFrame")
        l2.pack(fill="x")
        ttk.Label(l2, text="Densité", style="CDoux.TLabel").pack(side="left")
        ttk.Spinbox(l2, from_=0, to=45, textvariable=self.densite, width=5).pack(side="left", padx=8)
        ttk.Label(l2, text="%", style="CDoux.TLabel").pack(side="left", padx=(0, 8))
        ttk.Button(l2, text="🎲 Aléatoire", style="Second.TButton", command=self.obstacles_aleatoires).pack(side="left")
        ttk.Button(terrain, text="Effacer tous les obstacles", style="Second.TButton",
                   command=self.vider_obstacles).pack(fill="x", pady=(10, 0))

        # --- actions (toujours visibles)
        self.bouton = ttk.Button(panneau, text="▶  Démarrer", style="Action.TButton",
                                 command=self.basculer_lecture)
        self.bouton.pack(fill="x", pady=(14, 6))
        ligne = ttk.Frame(panneau)
        ligne.pack(fill="x")
        ttk.Button(ligne, text="↺  Réinitialiser", style="Second.TButton",
                   command=self.reinitialiser_robot).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(ligne, text="📊  Benchmark", style="Second.TButton",
                   command=self.comparer_methodes).pack(side="left", expand=True, fill="x", padx=(3, 0))

        # --- tableau de bord
        self.lbl_msg = tk.Label(panneau, text="", bg=P["panneau"], fg=P["ok"], anchor="w", justify="left",
                                wraplength=310, font=("Segoe UI Semibold", 10))
        self.lbl_msg.pack(fill="x", pady=(14, 6))
        grille = ttk.Frame(panneau)
        grille.pack(fill="x")
        self.valeurs = {}
        for i, (cle, nom) in enumerate([("longueur", "LONGUEUR"), ("explorees", "EXPLORÉES"),
                                        ("calcul", "CALCUL"), ("replanifs", "REPLANIFS"),
                                        ("pas", "PAS"), ("methode", "MÉTHODE")]):
            tuile = ttk.Frame(grille, style="Carte.TFrame", padding=(10, 7))
            tuile.grid(row=i // 3, column=i % 3, sticky="nsew", padx=2, pady=2)
            grille.columnconfigure(i % 3, weight=1, uniform="tuile")
            self.valeurs[cle] = tk.StringVar(value="-")
            ttk.Label(tuile, textvariable=self.valeurs[cle], style="Valeur.TLabel").pack(anchor="w")
            ttk.Label(tuile, text=nom, style="CDoux.TLabel").pack(anchor="w")
        self.maj_description_niveau()

    def maj_description_niveau(self):
        self.desc_niveau.set(self.DESCRIPTIONS[self.niveau.get()])

    def afficher_message(self, texte, couleur="ok"):
        self.lbl_msg.config(text=f"●  {texte}", fg=self.PALETTE[couleur])

    def au_redimensionnement(self, ev):
        if ev.width > 100 and ev.height > 100:
            self.largeur, self.hauteur = ev.width, ev.height
            self.redessiner()

    # ---------- projection 3D ----------
    def preparer_camera(self):
        a = math.radians(self.angle_deg.get())
        e = math.radians(self.inclinaison.get())
        self.cos_a, self.sin_a = math.cos(a), math.sin(a)
        self.sin_e, self.cos_e = math.sin(e), math.cos(e)
        t = self.terrain
        diagonale = math.hypot(t.lignes, t.colonnes)
        self.echelle = 0.95 * min(self.largeur / diagonale, self.hauteur / (diagonale * self.sin_e + 1.6))
        self.centre_x = self.largeur / 2
        self.centre_y = self.hauteur / 2 + 0.45 * self.echelle * self.cos_e

    def pt(self, x, y, z=0.0):
        """Point 3D (x=colonne, y=ligne, z=hauteur, repère centré) -> pixel écran."""
        xr = x * self.cos_a - y * self.sin_a
        yr = x * self.sin_a + y * self.cos_a
        return (self.centre_x + xr * self.echelle,
                self.centre_y + yr * self.echelle * self.sin_e - z * self.echelle * self.cos_e)

    def profondeur(self, x, y):
        return x * self.sin_a + y * self.cos_a        # plus grand = plus proche de la caméra

    def face_visible(self, nx, ny):
        return nx * self.sin_a + ny * self.cos_a > 1e-6

    def centre_case(self, case):
        l, c = case
        return c + 0.5 - self.terrain.colonnes / 2, l + 0.5 - self.terrain.lignes / 2

    def centre_robot(self):
        """Position visuelle du robot : interpolée entre la case précédente et la case actuelle."""
        x1, y1 = self.centre_case(self.depuis)
        x2, y2 = self.centre_case(self.position)
        p = self.progres
        return x1 + (x2 - x1) * p, y1 + (y2 - y1) * p

    @staticmethod
    def cotes_rectangle(x0, y0, x1, y1):
        return [((x0, y1), (x1, y1), (0, 1)), ((x0, y0), (x1, y0), (0, -1)),
                ((x1, y0), (x1, y1), (1, 0)), ((x0, y0), (x0, y1), (-1, 0))]

    # ---------- souris ----------
    def case_sous_souris(self, ev):
        for item in reversed(self.cv.find_overlapping(ev.x, ev.y, ev.x, ev.y)):
            for tag in self.cv.gettags(item):
                if tag.startswith("case_"):
                    _, l, c = tag.split("_")
                    return int(l), int(c)
        return None

    def au_clic(self, ev):
        case = self.case_sous_souris(ev)
        if case is None:
            return
        mode = self.mode_clic.get()
        if mode in ("depart", "arrivee"):
            if self.en_cours:
                self.afficher_message("Mets en pause pour déplacer départ / arrivée.", "warn")
                return
            if case in self.terrain.obstacles or case in (self.arrivee, self.position):
                return
            if mode == "depart":
                self.depart = self.position = case
            else:
                self.arrivee = case
            self.planifier()
            return
        if self.en_cours and self.niveau.get() == 1:
            self.afficher_message("Niveau 1 : obstacles fixes pendant le déplacement.", "warn")
            return
        self.valeur_pinceau = case not in self.terrain.obstacles
        self.peindre(case)

    def au_glisser(self, ev):
        if self.mode_clic.get() != "obs" or self.valeur_pinceau is None:
            return
        if self.en_cours and self.niveau.get() == 1:
            return
        case = self.case_sous_souris(ev)
        if case is not None:
            self.peindre(case)

    def peindre(self, case):
        if case in (self.position, self.arrivee):
            return
        if self.valeur_pinceau:
            self.terrain.obstacles.add(case)
        else:
            self.terrain.obstacles.discard(case)
        self.modifie = True
        if not self.en_cours:
            self.planifier()
        else:
            self.redessiner()

    def debut_rotation(self, ev):
        self.x_rotation = ev.x

    def rotation_souris(self, ev):
        self.angle_deg.set((self.angle_deg.get() + (ev.x - self.x_rotation) * 0.5) % 360)
        self.x_rotation = ev.x
        self.redessiner()

    def au_changement_niveau(self):
        self.maj_description_niveau()
        self.arreter()
        self.planifier()

    def rafraichir_apres_edition(self):
        if not self.en_cours:
            self.planifier()

    # ---------- actions sur le terrain ----------
    def appliquer_taille(self):
        self.arreter()
        n = max(5, min(40, self.taille.get()))
        self.terrain = Terrain(n, n)
        self.depart, self.arrivee = (0, 0), (n - 1, n - 1)
        self.position = self.depart
        self.obstacles_aleatoires()

    def obstacles_aleatoires(self):
        self.arreter()
        t, d = self.terrain, self.densite.get() / 100
        t.obstacles.clear()
        for l in range(t.lignes):
            for c in range(t.colonnes):
                if (l, c) not in (self.depart, self.arrivee, self.position) and random.random() < d:
                    t.obstacles.add((l, c))
        self.position = self.depart
        self.planifier()

    def vider_obstacles(self):
        self.arreter()
        self.terrain.obstacles.clear()
        self.planifier()

    def reinitialiser_robot(self):
        self.arreter()
        self.position = self.depart
        self.nb_replanifs = self.nb_pas = 0
        self.cumul_replanif_ms = 0.0
        self.planifier()

    # ---------- planification ----------
    def planifier(self):
        budget = self.budget_ms.get() if self.niveau.get() == 3 else None
        res = calculer_itineraire(self.terrain, self.position, self.arrivee, self.methode.get(), budget)
        self.dernier, self.itineraire, self.visitees = res, res.chemin or [], res.visitees
        self.redessiner()
        self.maj_etat()

    # ---------- simulation ----------
    def basculer_lecture(self):
        if self.en_cours:
            self.arreter()
            return
        if self.position == self.arrivee:
            self.reinitialiser_robot()
        self.planifier()
        if not self.itineraire and self.niveau.get() == 1:
            messagebox.showinfo("Aucun chemin", "Aucun chemin n'existe entre le robot et l'arrivée.")
            return
        self.en_cours = True
        self.bouton.configure(text="⏸  Pause", style="Pause.TButton")
        self.pas_de_simulation()

    def arreter(self, figer=True):
        self.en_cours = False
        if figer:                                   # on coupe l'animation en cours
            if self.id_anim:
                self.racine.after_cancel(self.id_anim)
                self.id_anim = None
            self.progres = 1.0
            self.cap_visuel = self.cap_cible
        if hasattr(self, "bouton"):
            self.bouton.configure(text="▶  Démarrer", style="Action.TButton")

    # ---------- animation de marche ----------
    def lancer_animation(self, depuis, vers):
        self.depuis = depuis
        self.cap_cible = math.atan2(vers[0] - depuis[0], vers[1] - depuis[1])
        self.debut_anim = time.perf_counter()
        self.duree_anim = max(0.05, self.delai_ms.get() / 1000 * 0.95)
        self.progres = 0.0
        if self.id_anim:
            self.racine.after_cancel(self.id_anim)
        self.boucle_animation()

    def boucle_animation(self):
        self.id_anim = None
        self.progres = min(1.0, (time.perf_counter() - self.debut_anim) / self.duree_anim)
        ecart = (self.cap_cible - self.cap_visuel + math.pi) % (2 * math.pi) - math.pi
        self.cap_visuel += max(-0.6, min(0.6, ecart))            # le robot tourne progressivement
        if self.progres >= 1.0:
            self.cap_visuel = self.cap_cible
        self.redessiner()
        if self.progres < 1.0:
            self.id_anim = self.racine.after(30, self.boucle_animation)

    def evenements_aleatoires(self):
        """Niveaux 2-3 : un bloc apparaît (souvent sur le chemin prévu) ou disparaît."""
        if random.random() * 100 >= self.proba_chgt.get():
            return False
        t = self.terrain
        if random.random() < 0.5 or not t.obstacles:                     # apparition
            candidates = [c for c in self.itineraire[2:] if c != self.arrivee]
            if candidates and random.random() < 0.6:
                case = random.choice(candidates)
            else:
                case = (random.randrange(t.lignes), random.randrange(t.colonnes))
                if case in t.obstacles or case in (self.position, self.arrivee):
                    return False
            t.obstacles.add(case)
        else:                                                            # disparition
            t.obstacles.discard(random.choice(tuple(t.obstacles)))
        return True

    def pas_de_simulation(self):
        if not self.en_cours:
            return
        niv = self.niveau.get()
        if niv >= 2:
            a_change = self.evenements_aleatoires() | self.modifie
            self.modifie = False
            bloque = any(c in self.terrain.obstacles for c in self.itineraire)
            # niveau 2 : replanification seulement si le chemin est bloqué
            # niveau 3 : recalcul à chaque changement (un raccourci a pu apparaître)
            if bloque or not self.itineraire or (niv == 3 and a_change):
                self.planifier()
                if self.itineraire:
                    self.nb_replanifs += 1
                    self.cumul_replanif_ms += self.dernier.duree_ms
        a_bouge = False
        if len(self.itineraire) >= 2:
            ancienne = self.position
            self.itineraire.pop(0)
            self.position = self.itineraire[0]
            self.nb_pas += 1
            self.lancer_animation(ancienne, self.position)     # le robot marche vers la case suivante
            a_bouge = True
        if self.position == self.arrivee:
            self.arreter(figer=False)                          # on laisse finir le dernier pas
            if not a_bouge:
                self.redessiner()
            self.maj_etat("Arrivée atteinte !")
            return
        if not a_bouge:
            self.redessiner()
        self.maj_etat()
        self.racine.after(int(self.delai_ms.get()), self.pas_de_simulation)

    # ---------- dessin 3D ----------
    def dessiner_cube(self, case, hauteur, marge, couleurs):
        """couleurs = (dessus, face_x, face_y, contour)"""
        t, cv = self.terrain, self.cv
        l, c = case
        x0, x1 = c - t.colonnes / 2 + marge, c + 1 - t.colonnes / 2 - marge
        y0, y1 = l - t.lignes / 2 + marge, l + 1 - t.lignes / 2 - marge
        tag = f"case_{l}_{c}"
        for p1, p2, (nx, ny) in self.cotes_rectangle(x0, y0, x1, y1):
            if self.face_visible(nx, ny):
                pts = [*self.pt(*p1, 0), *self.pt(*p2, 0), *self.pt(*p2, hauteur), *self.pt(*p1, hauteur)]
                cv.create_polygon(pts, fill=couleurs[2] if ny else couleurs[1], outline=couleurs[3], tags=tag)
        dessus = [*self.pt(x0, y0, hauteur), *self.pt(x1, y0, hauteur),
                  *self.pt(x1, y1, hauteur), *self.pt(x0, y1, hauteur)]
        cv.create_polygon(dessus, fill=couleurs[0], outline=couleurs[3], tags=tag)

    def boite_orientee(self, xc, yc, z0, z1, a, b, ux, uy, couleurs, tag):
        """Pavé tourné dans la direction (ux, uy). a = demi-longueur (avant), b = demi-largeur.
        couleurs = (dessus, avant/arrière, côtés, contour). Renvoie la fonction coin(su, sv)."""
        cv = self.cv
        vx, vy = -uy, ux

        def coin(su, sv):
            return xc + ux * a * su + vx * b * sv, yc + uy * a * su + vy * b * sv

        faces = [((1, -1), (1, 1), (ux, uy), 0), ((-1, -1), (-1, 1), (-ux, -uy), 0),
                 ((-1, 1), (1, 1), (vx, vy), 1), ((-1, -1), (1, -1), (-vx, -vy), 1)]
        for s1, s2, (nx, ny), cote in faces:
            if self.face_visible(nx, ny):
                p1, p2 = coin(*s1), coin(*s2)
                pts = [*self.pt(*p1, z0), *self.pt(*p2, z0), *self.pt(*p2, z1), *self.pt(*p1, z1)]
                cv.create_polygon(pts, fill=couleurs[1] if cote == 0 else couleurs[2],
                                  outline=couleurs[3], tags=tag)
        dessus = [*self.pt(*coin(1, 1), z1), *self.pt(*coin(1, -1), z1),
                  *self.pt(*coin(-1, -1), z1), *self.pt(*coin(-1, 1), z1)]
        cv.create_polygon(dessus, fill=couleurs[0], outline=couleurs[3], tags=tag)
        return coin

    def dessiner_robot(self, case):
        """Petit robot qui marche : jambes et bras qui se balancent, corps qui rebondit, tête avec visière."""
        cv, S = self.cv, self.echelle
        xc, yc = self.centre_robot()
        tag = f"case_{case[0]}_{case[1]}"
        ux, uy = math.cos(self.cap_visuel), math.sin(self.cap_visuel)      # direction de marche
        vx, vy = -uy, ux                                                   # côté du robot
        marche = self.progres < 1.0
        phi = math.pi * (self.nb_pas + self.progres)
        balancement = math.sin(phi) if marche else 0.0
        rebond = 0.05 * abs(math.sin(math.pi * self.progres)) if marche else 0.0

        # ombre au sol
        bx, by = self.pt(xc, yc, 0)
        r = 0.3 * S
        cv.create_oval(bx - r, by - r * self.sin_e, bx + r, by + r * self.sin_e,
                       fill="#020617", outline="", tags=tag)

        def jambe(cote):
            hx, hy = xc + vx * 0.11 * cote, yc + vy * 0.11 * cote
            s = balancement * cote * 0.2
            lever = 0.08 * max(0.0, cote * math.cos(phi)) if marche else 0.0
            hanche = self.pt(hx, hy, 0.3 + rebond)
            pied = self.pt(hx + ux * s, hy + uy * s, 0.03 + lever)
            cv.create_line(*hanche, *pied, fill="#64748b", width=max(3, 0.11 * S),
                           capstyle="round", tags=tag)
            cv.create_oval(pied[0] - 0.09 * S, pied[1] - 0.05 * S, pied[0] + 0.09 * S, pied[1] + 0.05 * S,
                           fill="#1e293b", outline="", tags=tag)

        def bras(cote):
            ex, ey = xc + vx * 0.25 * cote, yc + vy * 0.25 * cote
            s = -balancement * cote * 0.18                     # les bras bougent à l'opposé des jambes
            epaule = self.pt(ex, ey, 0.56 + rebond)
            main = self.pt(ex + ux * s, ey + uy * s, 0.36 + rebond)
            cv.create_line(*epaule, *main, fill="#94a3b8", width=max(3, 0.08 * S),
                           capstyle="round", tags=tag)
            cv.create_oval(main[0] - 0.05 * S, main[1] - 0.05 * S, main[0] + 0.05 * S, main[1] + 0.05 * S,
                           fill="#e2e8f0", outline="", tags=tag)

        def corps():
            self.boite_orientee(xc, yc, 0.30 + rebond, 0.64 + rebond, 0.13, 0.19, ux, uy,
                                ("#7dd3fc", "#0ea5e9", "#0284c7", "#075985"), tag)
            # petit voyant sur le torse
            if self.face_visible(ux, uy):
                voyant = self.pt(xc + ux * 0.135, yc + uy * 0.135, 0.5 + rebond)
                cv.create_oval(voyant[0] - 0.03 * S, voyant[1] - 0.03 * S, voyant[0] + 0.03 * S,
                               voyant[1] + 0.03 * S, fill="#facc15", outline="", tags=tag)

        def tete():
            z0, z1 = 0.68 + rebond, 0.90 + rebond
            coin = self.boite_orientee(xc, yc, z0, z1, 0.12, 0.15, ux, uy,
                                       ("#f1f5f9", "#cbd5e1", "#94a3b8", "#475569"), tag)
            if self.face_visible(ux, uy):                      # visière + yeux sur la face avant
                h = z1 - z0
                visiere = [*self.pt(*coin(1.0, -0.78), z0 + 0.2 * h), *self.pt(*coin(1.0, 0.78), z0 + 0.2 * h),
                           *self.pt(*coin(1.0, 0.78), z1 - 0.15 * h), *self.pt(*coin(1.0, -0.78), z1 - 0.15 * h)]
                cv.create_polygon(visiere, fill="#0f172a", outline="", tags=tag)
                for sv in (-0.42, 0.42):
                    ex, ey = self.pt(*coin(1.02, sv), z0 + 0.5 * h)
                    cv.create_oval(ex - 0.035 * S, ey - 0.035 * S, ex + 0.035 * S, ey + 0.035 * S,
                                   fill="#22d3ee", outline="", tags=tag)
            base, haut = self.pt(xc, yc, z1), self.pt(xc, yc, z1 + 0.14)       # antenne
            cv.create_line(*base, *haut, fill="#475569", width=2, tags=tag)
            cv.create_oval(haut[0] - 0.04 * S, haut[1] - 0.04 * S, haut[0] + 0.04 * S, haut[1] + 0.04 * S,
                           fill="#f43f5e", outline="", tags=tag)

        # algorithme du peintre : du plus loin au plus proche
        parties = []
        for cote in (-1, 1):
            parties.append((self.profondeur(xc + vx * 0.11 * cote, yc + vy * 0.11 * cote), 0, lambda c=cote: jambe(c)))
            parties.append((self.profondeur(xc + vx * 0.25 * cote, yc + vy * 0.25 * cote), 1, lambda c=cote: bras(c)))
        parties.append((self.profondeur(xc, yc), 2, corps))
        parties.append((self.profondeur(xc, yc), 3, tete))
        parties.sort(key=lambda t: (t[0], t[1]))
        for _, _, dessiner in parties:
            dessiner()

    def dessiner_arrivee(self, case):
        cv = self.cv
        self.dessiner_cube(case, 0.3, 0.15, ("#4ade80", "#15803d", "#166534", "#14532d"))
        xc, yc = self.centre_case(case)
        bas, haut, milieu = self.pt(xc, yc, 0.3), self.pt(xc, yc, 1.2), self.pt(xc, yc, 0.85)
        tag = f"case_{case[0]}_{case[1]}"
        cv.create_line(*bas, *haut, fill="#475569", width=2, tags=tag)
        d = 0.4 * self.echelle
        cv.create_polygon(haut[0], haut[1], haut[0] + d, (haut[1] + milieu[1]) / 2, milieu[0], milieu[1],
                          fill="#ef4444", outline="#991b1b", tags=tag)

    def redessiner(self):
        cv, t = self.cv, self.terrain
        cv.delete("all")
        self.preparer_camera()

        # socle (épaisseur du plateau)
        x_min, x_max, y_min, y_max = -t.colonnes / 2, t.colonnes / 2, -t.lignes / 2, t.lignes / 2
        for p1, p2, (nx, ny) in self.cotes_rectangle(x_min, y_min, x_max, y_max):
            if self.face_visible(nx, ny):
                pts = [*self.pt(*p1, 0), *self.pt(*p2, 0), *self.pt(*p2, -0.35), *self.pt(*p1, -0.35)]
                cv.create_polygon(pts, fill="#334155" if ny else "#1e293b", outline="#0b1220")

        # dalles du sol
        for l in range(t.lignes):
            for c in range(t.colonnes):
                x0, y0 = c - t.colonnes / 2, l - t.lignes / 2
                if (l, c) == self.depart:
                    couleur = "#b45309"
                elif self.afficher_visitees.get() and (l, c) in self.visitees:
                    couleur = "#1e3a8a"
                else:
                    couleur = "#1b2740" if (l + c) % 2 == 0 else "#202d49"
                pts = [*self.pt(x0, y0), *self.pt(x0 + 1, y0), *self.pt(x0 + 1, y0 + 1), *self.pt(x0, y0 + 1)]
                cv.create_polygon(pts, fill=couleur, outline="#2b3b57", tags=f"case_{l}_{c}")

        # chemin : ligne rouge posée sur le sol
        if len(self.itineraire) >= 2:
            coords = []
            for case in self.itineraire:
                coords += self.pt(*self.centre_case(case), 0.04)
            epaisseur = max(3, self.echelle // 7)
            cv.create_line(*coords, fill="#7f1d3a", width=epaisseur + 5,
                           capstyle="round", joinstyle="round")            # halo
            cv.create_line(*coords, fill="#f43f5e", width=epaisseur,
                           capstyle="round", joinstyle="round")

        # objets 3D triés du plus loin au plus proche (algorithme du peintre)
        objets = [(self.profondeur(*self.centre_case(c)), 0, "obs", c) for c in t.obstacles]
        objets.append((self.profondeur(*self.centre_case(self.arrivee)), 1, "arr", self.arrivee))
        objets.append((self.profondeur(*self.centre_robot()), 2, "rob", self.position))
        objets.sort()
        for _, _, genre, case in objets:
            if genre == "obs":
                hauteur = 0.8 + ((case[0] * 7 + case[1] * 13) % 5) * 0.06
                self.dessiner_cube(case, hauteur, 0.04, ("#94a3b8", "#64748b", "#475569", "#334155"))
            elif genre == "arr":
                self.dessiner_arrivee(case)
            else:
                self.dessiner_robot(case)

    def maj_etat(self, message=None):
        res = self.dernier
        if message is not None:
            self.afficher_message(message, "ok")
        elif res.etat == "trouve":
            self.afficher_message("Chemin trouvé", "ok")
        elif res.etat == "approx":
            self.afficher_message("Temps dépassé : chemin approché", "warn")
        elif self.en_cours:
            self.afficher_message("Aucun chemin, le robot attend...", "warn")
        else:
            self.afficher_message("Aucun chemin possible", "err")
        v = self.valeurs
        v["longueur"].set(len(self.itineraire) - 1 if self.itineraire else "-")
        v["explorees"].set(len(res.visitees))
        v["calcul"].set(f"{res.duree_ms:.1f} ms")
        v["replanifs"].set(self.nb_replanifs)
        v["pas"].set(self.nb_pas)
        v["methode"].set(self.methode.get())

    # ---------- comparaison des algorithmes ----------
    def comparer_methodes(self):
        self.arreter()
        lignes = []
        for methode in METHODES:
            durees, res = [], None
            for _ in range(20):
                res = calculer_itineraire(self.terrain, self.position, self.arrivee, methode)
                durees.append(res.duree_ms)
            lignes.append((methode, f"{sum(durees) / len(durees):.3f}",
                           len(res.chemin) - 1 if res.chemin else "-", len(res.visitees)))
        fen = tk.Toplevel(self.racine)
        fen.title("Comparaison des algorithmes (terrain actuel)")
        fen.configure(bg=self.PALETTE["panneau"])
        tab = ttk.Treeview(fen, columns=("a", "t", "l", "e"), show="headings", height=len(lignes))
        for col, nom, largeur in [("a", "Algorithme", 130), ("t", "Temps moyen (ms)", 130),
                                  ("l", "Longueur chemin", 120), ("e", "Cases explorées", 120)]:
            tab.heading(col, text=nom)
            tab.column(col, width=largeur, anchor="center")
        for ligne in lignes:
            tab.insert("", "end", values=ligne)
        tab.pack(padx=10, pady=10)
        ttk.Label(fen, text="Moyenne sur 20 exécutions, du robot vers l'arrivée.").pack(pady=(0, 8))
        print("Algorithme | temps moyen (ms) | longueur | cases explorées")
        for ligne in lignes:
            print(" | ".join(str(x) for x in ligne))


if __name__ == "__main__":
    racine = tk.Tk()
    FenetreRobot3D(racine)
    racine.mainloop()