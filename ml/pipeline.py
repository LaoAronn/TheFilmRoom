class BasketballPipeline:

    def __init__(self, config):
        self.config = config

    def process(self, video_path, rosters):
        detections = self.detect_objects(video_path)

        tracks = self.track_players(
            video_path,
            detections
        )

        teams = self.classify_teams(
            video_path,
            tracks
        )

        identities = self.recognize_players(
            video_path,
            tracks,
            teams,
            rosters
        )

        court_positions = self.map_court(
            video_path,
            tracks
        )

        return self.generate_results(
            video_path,
            tracks,
            teams,
            identities,
            court_positions
        )
