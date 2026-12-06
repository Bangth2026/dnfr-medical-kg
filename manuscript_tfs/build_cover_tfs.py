from docx import Document
from docx.shared import Pt
import sys
d = Document()
st = d.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(11)
P = lambda t, b=False: (lambda p: (p.add_run(t).__setattr__('bold', b), p))(d.add_paragraph())
P("5 December 2026")
P("To the Editor-in-Chief\nIEEE Transactions on Fuzzy Systems")
P("Dear Editor-in-Chief,")
P("We submit the manuscript “Should a Neuro-Fuzzy Reasoner Learn Its T-Norm? Identifiability of Parametric "
  "T-Norms in Differentiable Path Reasoning on Medical Knowledge Graphs” for consideration as a Full Paper in the "
  "Regular category of IEEE Transactions on Fuzzy Systems.")
P("Neuro-fuzzy systems routinely learn the parameter of a t-norm family together with membership functions and "
  "weights, and the learned operator is often read as a property of the problem. The manuscript asks whether the "
  "training objective actually determines such a parameter. We show that for non-positive parameters the "
  "Schweizer–Sklar t-norm is the product t-norm applied to transformed memberships, so learned memberships can "
  "absorb much of the operator, and that additive path models with non-negative terms have an exact edge-level "
  "Shapley attribution whatever their t-norm. We then test these points with a practical identifiability procedure "
  "(restarts, converged profiles reported with the disagreement between optimisation chains, single-parameter "
  "profiles and comparison with held-out accuracy) on three medical link-prediction tasks with ten random splits "
  "each and one pre-specified decision rule for difference and equivalence, and on a standard Takagi\u2013Sugeno\u2013Kang "
  "classifier with Schweizer\u2013Sklar and Hamacher t-norms. A positive control with a TSK teacher of known "
  "t-norm shows that the procedure has power: it excluded the product from 3000 samples and returned wide, "
  "unresolved profiles from 300, close to the benchmark sizes.")
P("The findings bear directly on the design of neuro-fuzzy systems. The probabilistic-sum aggregation of evidence "
  "and the membership design carried the accuracy; a learned t-norm gave no consistent gain over the fixed product; "
  "the converged training loss located the t-norm parameter only within wide or disjoint intervals that moved between "
  "splits and missed the value preferred by held-out accuracy; and selecting the operator on validation data helped "
  "where learning it did not. The positive control shows that these results measure the information in the data rather than a blind spot of the procedure. We report them as they are, with every number generated from "
  "released result files, because they qualify a common practice in the field.")
P("The manuscript cites the work published in this journal on which it builds, including parametric conjunction "
  "operators, adjustable quasi-triangular norms, gradient training of TSK systems, explainability of rule-based "
  "fuzzy systems and recent fuzzy knowledge graph reasoning.")
P("Declarations. The manuscript is original, has not been published, and is not under consideration by any other "
  "journal. Both authors approved the submission. The study used only public, de-identified or aggregate data and "
  "required no ethics approval. The authors declare no competing interests and received no specific funding. "
  "Code, tests and all result files are public (https://github.com/Bangth2026/dnfr-medical-kg; Zenodo concept DOI "
  "10.5281/zenodo.23879352). As required by IEEE policy, the use of an AI system (Claude, Anthropic) to write and run "
  "analysis code under the authors’ direction and to draft and edit text is disclosed in the Acknowledgment; the "
  "authors checked every reported result against the released files and take full responsibility for the content.")
P("Thank you for considering our submission.")
P("Sincerely,")
P("Hai Bang Truong (corresponding author)\nFaculty of Engineering and Computer Science, Saigon International University, "
  "Ho Chi Minh City, Vietnam\ntruonghaibang@siu.edu.vn · ORCID 0000-0001-5094-3128\n\n"
  "Van An Phan Thi\nVNU University of Education, Vietnam National University, Hanoi, Vietnam")
d.save(sys.argv[1])
