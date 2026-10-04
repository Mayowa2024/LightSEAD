"""Generate frozen geometric calibration images without running any detectors."""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

RANDOM_SEED = 42
IMAGE_SIZE = 256
BORDER_MARGIN = 12
SAMPLES_PER_SHAPE = 20
SHAPE_CORNERS = dict(triangle=3, square=4, rectangle=4, pentagon=5, hexagon=6, circle=0)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_DIRECTORY = REPOSITORY_ROOT / "data/k_probe/synthetic_shapes"
PREVIEW_DIRECTORY = REPOSITORY_ROOT / "outputs/k_probe/synthetic_shapes_preview"


def rotate_points(points, rotation_deg):
    angle = np.deg2rad(rotation_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    return np.asarray(points, dtype=np.float64) @ rotation.T


def transform_points(points, centre, scale, rotation_deg):
    """Round once; these exact integer vertices are both rendered and annotated."""
    return np.rint(rotate_points(points, rotation_deg) * scale + centre).astype(np.int32)


def generate_triangle(rng):
    # Perturbed angular spacing and independent radii give non-equilateral,
    # non-degenerate triangles. Geometry is decided without detector feedback.
    angles = np.deg2rad(np.array([0, 120, 240]) + rng.uniform(-15, 15, 3))
    radii = rng.uniform(48, 65, 3)
    points = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    points[:, 1] *= rng.uniform(0.75, 1.25)
    return points - points.mean(axis=0)


def generate_square():
    return np.array([[-48, -48], [48, -48], [48, 48], [-48, 48]], dtype=np.float64)


def generate_rectangle(rng):
    aspect = float(rng.uniform(1.3, 2.5))
    half_width = 60.0
    half_height = half_width / aspect
    return np.array([[-half_width, -half_height], [half_width, -half_height],
                     [half_width, half_height], [-half_width, half_height]])


def generate_regular_polygon(num_vertices):
    angles = np.arange(num_vertices) * 2 * np.pi / num_vertices
    return np.column_stack((60 * np.cos(angles), 60 * np.sin(angles)))


def generate_circle(rng, scale):
    return int(np.rint(rng.uniform(42, 64) * scale))


def draw_polygon(image, vertices, intensity, thickness):
    # LINE_8 deliberately avoids adding anti-aliasing/blur to clean geometry.
    cv2.polylines(image, [vertices], True, int(intensity), int(thickness), cv2.LINE_8)


def generate_sample(shape, rng, filename):
    for _ in range(1000):
        centre = rng.uniform(80, 176, 2)
        rotation_deg = float(rng.uniform(0, 360))
        scale = float(rng.uniform(0.65, 1.15))
        thickness = int(rng.integers(1, 6))
        foreground = int(rng.integers(170, 256))
        background = int(rng.integers(0, 81))
        radius = None
        if shape == "circle":
            centre = np.rint(centre).astype(np.int32)
            radius = generate_circle(rng, scale)
            points = np.empty((0, 2), dtype=np.int32)
            lower, upper = centre - radius, centre + radius
        else:
            if shape == "triangle":
                template = generate_triangle(rng)
            elif shape == "square":
                template = generate_square()
            elif shape == "rectangle":
                template = generate_rectangle(rng)
            else:
                template = generate_regular_polygon(SHAPE_CORNERS[shape])
            points = transform_points(template, centre, scale, rotation_deg)
            lower, upper = points.min(axis=0), points.max(axis=0)
        stroke_margin = BORDER_MARGIN + (thickness + 1) // 2
        if np.any(lower < stroke_margin) or np.any(upper > IMAGE_SIZE - 1 - stroke_margin):
            continue
        image = np.full((IMAGE_SIZE, IMAGE_SIZE), background, dtype=np.uint8)
        if shape == "circle":
            cv2.circle(image, tuple(int(v) for v in centre), radius,
                       foreground, thickness, cv2.LINE_8)
        else:
            draw_polygon(image, points, foreground, thickness)
        annotation = dict(filename=filename, shape=shape, image_width=IMAGE_SIZE,
                          image_height=IMAGE_SIZE, corners=points.tolist(),
                          num_corners=len(points), rotation_deg=rotation_deg, scale=scale,
                          line_thickness=thickness, foreground_intensity=foreground,
                          background_intensity=background,
                          centre=[float(v) for v in centre], render_style="outline")
        if radius is not None:
            annotation["radius"] = radius
        return image, annotation
    raise RuntimeError(f"Could not sample safe geometry for {shape}")


def save_annotation(path, annotation):
    Path(path).write_text(json.dumps(annotation, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def save_manifest(path, rows):
    columns = ["sample_id", "filename", "shape", "num_corners", "rotation_deg", "scale",
               "line_thickness", "foreground_intensity", "background_intensity", "annotation_path"]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_preview(image, annotation, path):
    preview = cv2.cvtColor(image.copy(), cv2.COLOR_GRAY2BGR)
    for x, y in annotation["corners"]:
        cv2.drawMarker(preview, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 9, 1)
        cv2.circle(preview, (x, y), 4, (0, 255, 0), 1)
    # Separate label header preserves the shape view even near the top border.
    preview = cv2.copyMakeBorder(preview, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
    label = f"{annotation['shape']} | GT corners: {annotation['num_corners']}"
    cv2.putText(preview, label, (6, 21), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), preview):
        raise OSError(f"Could not save preview: {path}")


def validate_dataset(directory):
    directory = Path(directory)
    images = sorted((directory / "images").glob("*.jpg"))
    annotations = sorted((directory / "annotations").glob("*.json"))
    if len(images) != 120 or len(annotations) != 120:
        raise ValueError("Expected 120 JPEGs and 120 annotations")
    with (directory / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 120 or {r["filename"] for r in rows} != {p.name for p in images}:
        raise ValueError("Manifest does not cover all 120 images")
    counts = {shape: 0 for shape in SHAPE_CORNERS}
    for path in images:
        annotation = json.loads((directory / "annotations" / (path.stem + ".json")).read_text())
        shape = annotation["shape"]
        if annotation["filename"] != path.name:
            raise ValueError(f"Annotation filename mismatch: {path}")
        points = np.asarray(annotation["corners"], dtype=np.int32).reshape(-1, 2)
        if len(points) != SHAPE_CORNERS[shape] or annotation["num_corners"] != len(points):
            raise ValueError(f"Wrong GT count: {path}")
        if (points < BORDER_MARGIN).any() or (points >= IMAGE_SIZE - BORDER_MARGIN).any():
            raise ValueError(f"Unsafe GT vertices: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Unreadable or wrong-sized image: {path}")
        counts[shape] += 1
    if any(count != SAMPLES_PER_SHAPE for count in counts.values()):
        raise ValueError(f"Wrong family counts: {counts}")
    return counts


def generate_clean_dataset():
    # Preserve the frozen dataset and previews on accidental reruns.
    if DATA_DIRECTORY.exists() or PREVIEW_DIRECTORY.exists():
        raise FileExistsError("Synthetic dataset or previews already exist; refusing to overwrite frozen files")
    (DATA_DIRECTORY / "images").mkdir(parents=True)
    (DATA_DIRECTORY / "annotations").mkdir()
    PREVIEW_DIRECTORY.mkdir(parents=True)
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for shape in SHAPE_CORNERS:
        for number in range(1, SAMPLES_PER_SHAPE + 1):
            filename = f"{shape}_{number:03}.jpg"
            image, annotation = generate_sample(shape, rng, filename)
            path = DATA_DIRECTORY / "images" / filename
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 100]):
                raise OSError(f"Could not save image: {path}")
            annotation_path = f"annotations/{Path(filename).stem}.json"
            save_annotation(DATA_DIRECTORY / annotation_path, annotation)
            row = {key: annotation[key] for key in ["filename", "shape", "num_corners",
                   "rotation_deg", "scale", "line_thickness", "foreground_intensity", "background_intensity"]}
            rows.append(dict(sample_id=len(rows) + 1, **row, annotation_path=annotation_path))
            if number in (1, 11):
                # Mark a decoded copy of the actual saved JPEG, never the source file.
                saved_image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                save_preview(saved_image, annotation, PREVIEW_DIRECTORY / filename.replace(".jpg", ".png"))
    save_manifest(DATA_DIRECTORY / "manifest.csv", rows)
    (DATA_DIRECTORY / "README.md").write_text(
        "# Frozen synthetic geometry calibration dataset\n\n"
        "This controlled dataset calibrates classical SKD K-target detectors using 120 "
        "256x256 grayscale JPEGs: 20 each of triangle, square, rectangle, pentagon, hexagon, "
        "and circle. Each image contains exactly one outlined main shape. "
        "Circles have zero GT corners and serve as negative controls. No detectors are used "
        "to generate images or annotations.\n\n"
        "Seed 42 varies centre position (80–176 pixels per axis), rotation (0–360 degrees), "
        "scale (0.65–1.15), stroke thickness (1–5 pixels), foreground (170–255), "
        "and background (0–80). Triangles vary angular spacing, vertex radii and aspect. "
        "Squares are true squares before transformation; rectangles have aspect 1.3–2.5; "
        "pentagons and hexagons are regular before rasterisation. Circle radii vary with scale. "
        "Rotation metadata is recorded for circles although their appearance is rotation invariant.\n\n"
        "Polygon GT [x, y] coordinates are the exact integer vertices passed to OpenCV "
        "polylines, obtained by rounding transformed mathematical vertices once. Pixel rounding "
        "can introduce subpixel departures from ideal equal sides or right angles. "
        "GT describes the stroke centreline vertices, not additional raster or stroke-edge corners. "
        "Circles record an integer centre/radius and an empty corners list. "
        "Unsafe transforms are resampled; a 12-pixel margin plus stroke allowance prevents clipping. "
        "No blur, noise, shadows, clutter, occlusion or antialiasing is applied. JPEG is saved "
        "at quality 100; JPEG encoding may still introduce minor compression differences.\n\n"
        "Annotations match the calibration loader's shape/corners schema. Manifest annotation "
        "paths are relative to this dataset directory. Previews show red crosses and green "
        "rings at GT vertices, with labels in a separate header; source images remain unmarked.\n\n"
        "Do not modify this dataset after generation. The generator refuses to overwrite it. "
        "checksums.sha256 freezes image and annotation contents. The real_20 probe set is separate "
        "and must never be used for calibration. Future calibration evaluates precision, recall, "
        "F1, false positives/image, circle false positives and localisation error.\n\n"
        f"Generated with NumPy {np.__version__}, OpenCV {cv2.__version__}.\n",
        encoding="utf-8",
    )
    counts = validate_dataset(DATA_DIRECTORY)
    paths = sorted((DATA_DIRECTORY / "images").glob("*.jpg")) + sorted((DATA_DIRECTORY / "annotations").glob("*.json"))
    (DATA_DIRECTORY / "checksums.sha256").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(DATA_DIRECTORY)}\n" for p in paths))
    for shape, count in counts.items():
        print(f"{shape:<10}: {count} images, {count * SHAPE_CORNERS[shape]} total GT corners")
    print("\nTOTAL: 120 images")
    print(f"Dataset: {DATA_DIRECTORY}\nPreviews: {PREVIEW_DIRECTORY}")


EXPANDED_PREVIEW_DIRECTORY = REPOSITORY_ROOT / "outputs/k_probe/synthetic_shapes_preview_expanded"
EXPANDED_SHAPES = dict(SHAPE_CORNERS, ellipse=0, arc=0)
CONTRAST_LEVELS = [15, 25, 40, 60, 100, 170]


def generate_variant(shape, rng, filename, condition):
    """Image formation changes never change centreline GT after rendering."""
    contrast, polarity, thickness, blur, noise, quality, aa = condition
    for _ in range(1000):
        centre = rng.uniform(80, 176, 2)
        rotation = float(rng.uniform(0, 360))
        scale = float(rng.uniform(0.65, 1.15))
        smooth = shape in ("circle", "ellipse", "arc")
        extra = {}
        if smooth:
            centre = np.rint(centre).astype(np.int32)
            radius = generate_circle(rng, scale)
            axes = (radius, radius if shape == 'circle' else int(round(radius * rng.uniform(.45, .8))))
            lower, upper = centre - radius, centre + radius
            points = np.empty((0, 2), np.int32)
            extra = dict(axes=list(axes), centre=centre.tolist())
            if shape == 'arc':
                extra.update(start_angle=0, end_angle=float(rng.uniform(100, 280)))
        else:
            if shape == 'triangle':
                template = generate_triangle(rng)
                template[:, 1] *= rng.uniform(.5, 1.5)
            elif shape == 'square': template = generate_square()
            elif shape == 'rectangle':
                aspect = float(rng.choice([1.3, 2., 3., 4.]))
                template = np.array([[-65,-65/aspect],[65,-65/aspect],[65,65/aspect],[-65,65/aspect]])
                extra['aspect_ratio'] = aspect
            else:
                n = EXPANDED_SHAPES[shape]
                angles = np.arange(n) * 2*np.pi/n + rng.uniform(-.08, .08, n)
                template = np.column_stack((60*np.cos(angles),60*np.sin(angles)))
                template *= [rng.uniform(.7,1.2),rng.uniform(.7,1.2)]
            points = transform_points(template, centre, scale, rotation)
            if not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) < 100: continue
            lower, upper = points.min(0),points.max(0)
        margin = BORDER_MARGIN + (thickness+1)//2 + int(np.ceil(3*blur))
        if (lower < margin).any() or (upper > IMAGE_SIZE-1-margin).any(): continue
        low = int(rng.integers(10, 246-contrast))
        foreground, background = ((low+contrast,low) if polarity=='bright_on_dark' else (low,low+contrast))
        image = np.full((IMAGE_SIZE,IMAGE_SIZE),background,np.uint8)
        line_type = cv2.LINE_AA if aa else cv2.LINE_8
        if smooth:
            cv2.ellipse(image,tuple(int(v) for v in centre),axes,rotation,0,
                        extra.get('end_angle',360),foreground,thickness,line_type)
        else: cv2.polylines(image,[points],True,foreground,thickness,line_type)
        if blur: image=cv2.GaussianBlur(image,(0,0),blur)
        if noise: image=np.clip(np.rint(image.astype(float)+rng.normal(0,noise,image.shape)),0,255).astype(np.uint8)
        annotation=dict(filename=filename,shape=shape,image_width=IMAGE_SIZE,image_height=IMAGE_SIZE,
                        corners=points.tolist(),num_corners=len(points),rotation_deg=rotation,scale=scale,
                        line_thickness=thickness,foreground_intensity=foreground,background_intensity=background,
                        contrast_difference=contrast,polarity=polarity,blur_sigma=blur,noise_std=noise,
                        jpeg_quality=quality,anti_aliased=aa,variation_category='controlled_image_formation',
                        centre=[float(v) for v in centre],render_style='outline',**{k:v for k,v in extra.items() if k!='centre'})
        return image,annotation
    raise RuntimeError(f'Cannot sample safe variant: {shape}')


def validate_expanded_dataset(directory):
    """Validate complete expanded files, metadata, bounds, and smooth negatives."""
    directory=Path(directory)
    images=sorted((directory/'images').glob('*.jpg'))
    annotations=sorted((directory/'annotations').glob('*.json'))
    if len(images)!=792 or len(annotations)!=792:
        raise ValueError('Expected 792 images and matching annotations')
    if {p.stem for p in images}!={p.stem for p in annotations}:
        raise ValueError('Image/annotation mismatch')
    for path in images:
        a=json.loads((directory/'annotations'/path.with_suffix('.json').name).read_text())
        image=cv2.imread(str(path),0)
        if image is None or image.shape!=(256,256): raise ValueError(path)
        points=np.asarray(a['corners'],dtype=float).reshape(-1,2)
        if len(points)!=EXPANDED_SHAPES[a['shape']] or a['num_corners']!=len(points): raise ValueError(path)
        if not np.isfinite(points).all() or (points<0).any() or (points>=256).any():raise ValueError(path)
        if '_var_' in path.name:
            if a['contrast_difference']!=abs(a['foreground_intensity']-a['background_intensity']):raise ValueError(path)
            if a['blur_sigma'] not in [0,.5,1,1.5] or a['noise_std'] not in [0,2,5,10]:raise ValueError(path)
    return len(images)


def expand_dataset():
    """Append deterministic variants; never overwrite existing images/annotations."""
    archive=REPOSITORY_ROOT/'outputs/k_probe/archive/pilot_calibration_v1'
    if not (archive/'calibration/best_parameters.json').is_file():
        raise FileNotFoundError('Verified pilot archive required before expansion')
    existing_images=sorted((DATA_DIRECTORY/'images').glob('*.jpg'))
    if len(existing_images)!=120:
        raise ValueError('Expansion expects the preserved initial 120-image dataset; refusing to overwrite')
    validate_dataset(DATA_DIRECTORY)
    if EXPANDED_PREVIEW_DIRECTORY.exists(): raise FileExistsError(EXPANDED_PREVIEW_DIRECTORY)
    plans=[]
    for shape in EXPANDED_SHAPES:
        for i in range(1,85):
            filename=f'{shape}_var_{i:03}.jpg'
            if (DATA_DIRECTORY/'images'/filename).exists() or (DATA_DIRECTORY/'annotations'/Path(filename).with_suffix('.json')).exists():
                raise FileExistsError(filename)
            plans.append((shape,i,filename))
    rng=np.random.default_rng(RANDOM_SEED)
    # 6 contrasts x 2 polarities x 7 independent rendering combinations per family.
    conditions={}
    for shape in EXPANDED_SHAPES:
        pool=[]
        for repeat in range(7):
            for ci,contrast in enumerate(CONTRAST_LEVELS):
                for pi,polarity in enumerate(['bright_on_dark','dark_on_bright']):
                    index=repeat*12+ci*2+pi
                    pool.append((contrast,polarity,1+index%8,[0,.5,1.,1.5][(index//2+repeat)%4],
                                 [0,2,5,10][(index//3+ci)%4],[100,95,85,70][(index+repeat)%4],bool((index//2+repeat)%2)))
        conditions[shape]=[pool[i] for i in rng.permutation(len(pool))]
    EXPANDED_PREVIEW_DIRECTORY.mkdir(parents=True)
    selected=set()
    for shape,i,filename in plans:
        image,annotation=generate_variant(shape,rng,filename,conditions[shape][i-1])
        path=DATA_DIRECTORY/'images'/filename
        if not cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,annotation['jpeg_quality']]): raise OSError(path)
        save_annotation(DATA_DIRECTORY/'annotations'/Path(filename).with_suffix('.json'),annotation)
        categories=[]
        if annotation['contrast_difference']==15: categories.append('low_contrast')
        if annotation['polarity']=='dark_on_bright': categories.append('inverted')
        if annotation['blur_sigma']==1.5: categories.append('blurred')
        if annotation['noise_std']==10: categories.append('noisy')
        if annotation['line_thickness']==1: categories.append('thin')
        if annotation['line_thickness']==8: categories.append('thick')
        if annotation['anti_aliased']: categories.append('anti_aliased')
        if shape in ('circle','ellipse','arc'): categories.append(shape)
        if annotation['contrast_difference']==170: categories.append('high_contrast')
        # Two conditions per shape plus category coverage, with descriptive labels.
        keys=[shape+'_'+cat for cat in categories]
        if i in (1,42) or any(key not in selected for key in keys):
            save_preview(cv2.imread(str(path),0),annotation,EXPANDED_PREVIEW_DIRECTORY/Path(filename).with_suffix('.png'))
            selected.update(keys)
    rows=[]
    for path in sorted((DATA_DIRECTORY/'annotations').glob('*.json')):
        a=json.loads(path.read_text());clean='_var_' not in a['filename']
        values=dict(a)
        if clean:
            values.update(contrast_difference=abs(a['foreground_intensity']-a['background_intensity']),
                          polarity='bright_on_dark',blur_sigma=0,noise_std=0,jpeg_quality=100,
                          anti_aliased=False,variation_category='clean')
        keys=['filename','shape','num_corners','rotation_deg','scale','line_thickness','foreground_intensity',
              'background_intensity','contrast_difference','polarity','blur_sigma','noise_std','jpeg_quality',
              'anti_aliased','variation_category']
        rows.append(dict(sample_id=len(rows)+1,**{key:values[key] for key in keys},
                         annotation_path=f'annotations/{path.name}'))
    with (DATA_DIRECTORY/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    readme=DATA_DIRECTORY/'README.md'
    readme.write_text(readme.read_text()+'\n## Controlled expansion\n\n'
        'The initial 120 clean image/annotation files remain byte-identical. Added 84 variants per family '
        '(672 total), including ellipse and smooth arc: 792 images in the same dataset. Seed 42. '
        'Each family crosses contrasts 15/25/40/60/100/170 with both polarities seven times. '
        'Thickness 1–8, blur sigma 0/0.5/1/1.5, Gaussian noise std 0/2/5/10, '
        'LINE_8/LINE_AA and JPEG quality 100/95/85/70 are controlled, balanced combinations, '
        'not a full factorial. Contrast records pre-blur/noise foreground-background differences. '
        'Geometry is resampled only for safe bounds; GT is never shifted after image formation. '
        'Triangles and convex pentagons/hexagons vary corner angles. Rectangles use aspect 1.3/2/3/4. '
        'Circles, ellipses and smooth arcs have zero GT by benchmark convention; arc endpoints are '
        'not geometric corners and detections there are FP. There are no junction families. '
        'No weather, homographies, viewpoint changes, clutter or occlusion are introduced. '
        'Old clean annotations stay unchanged; new metadata is supplied in the extended manifest. '
        'This version supersedes the initial 120-only size description above.\n')
    paths=sorted((DATA_DIRECTORY/'images').glob('*.jpg'))+sorted((DATA_DIRECTORY/'annotations').glob('*.json'))
    (DATA_DIRECTORY/'checksums.sha256').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(DATA_DIRECTORY)}\n' for p in paths))
    validate_expanded_dataset(DATA_DIRECTORY)
    from collections import Counter
    print('TOTAL:',len(rows))
    for key in ['shape','contrast_difference','blur_sigma','noise_std','polarity','line_thickness']:
        print(key,dict(Counter(r[key] for r in rows)))
    print('contrast buckets',dict(Counter('low (15-25)' if int(r['contrast_difference'])<=25 else 'medium (40-60)' if int(r['contrast_difference'])<=60 else 'high (100+)' for r in rows)))
    print('Smooth negatives:',sum(r['shape'] in ('circle','ellipse','arc') for r in rows))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expand", action="store_true", help="Append controlled variants to preserved clean set")
    args = parser.parse_args()
    if args.expand:
        expand_dataset()
    else:
        generate_clean_dataset()


if __name__ == "__main__":
    main()
